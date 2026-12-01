"""
Utilità per allenare e riusare modelli word2vec su corpora già tokenizzati
(un enunciato per riga, token separati da spazio — il formato prodotto da
`nlp.parlamento.prepare_corpus`).

L'allenamento su un corpus di decine di milioni di token richiede da qualche
decina di secondi a qualche minuto: `train_word2vec` salva il modello su disco
e lo ricarica nelle esecuzioni successive invece di riallenarlo, cosa
particolarmente utile quando lo stesso periodo viene riaperto più volte nel
corso della lezione.
"""

import json
from pathlib import Path

import networkx as nx
import numpy as np
from gensim.models import Word2Vec
from pyvis.network import Network


class CorpusSentences:
    """Itera le righe (già tokenizzate) di uno o più file di testo.

    A differenza di un generatore, è riutilizzabile: ogni chiamata a `__iter__`
    riapre i file da capo, come richiede `gensim` per allenare su più epoche.
    """

    def __init__(self, paths: str | Path | list[str | Path]):
        if isinstance(paths, (str, Path)):
            paths = [paths]
        self.paths = [Path(p) for p in paths]

    def __iter__(self):
        for path in self.paths:
            with open(path, encoding="utf-8") as f:
                for line in f:
                    tokens = line.split()
                    if tokens:
                        yield tokens


def train_word2vec(
    paths: str | Path | list[str | Path],
    model_path: str | Path | None = None,
    force_retrain: bool = False,
    **word2vec_kwargs,
) -> Word2Vec:
    """Allena (o ricarica) un modello word2vec su uno o più file di corpus.

    Args:
        paths: uno o più file di testo tokenizzato (un enunciato per riga).
        model_path: se fornito, il modello viene salvato lì dopo l'allenamento
            e ricaricato da lì nelle chiamate successive, senza riallenare.
        force_retrain: se True, riallena anche se un modello salvato esiste già.
        **word2vec_kwargs: passati direttamente a `gensim.models.Word2Vec`
            (es. vector_size, window, min_count, sg, epochs, seed, workers).
    """
    if model_path is not None:
        model_path = Path(model_path)
        if model_path.exists() and not force_retrain:
            return Word2Vec.load(str(model_path))

    model = Word2Vec(sentences=CorpusSentences(paths), **word2vec_kwargs)

    if model_path is not None:
        model_path.parent.mkdir(parents=True, exist_ok=True)
        model.save(str(model_path))

    return model


def pca_2d(vectors: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Proietta un array di vettori (n, d) sulle prime due componenti principali.

    Implementata direttamente via SVD (come nel notebook sull'embedding),
    per rendere esplicito che la PCA qui non è altro che una rotazione dello
    spazio verso le direzioni di massima varianza.

    Returns:
        (proiezione, varianza_spiegata): la proiezione ha forma (n, 2);
        varianza_spiegata è la frazione di varianza totale catturata da
        ciascuna delle due componenti.
    """
    centrati = vectors - vectors.mean(axis=0)
    U, S, Vt = np.linalg.svd(centrati, full_matrices=False)
    varianza_spiegata = (S[:2] ** 2) / np.sum(S**2)
    return centrati @ Vt[:2].T, varianza_spiegata


def content_word_frequencies(
    model: Word2Vec, stopwords: set[str], min_len: int = 3
) -> list[tuple[str, int]]:
    """Frequenze delle parole di contenuto nel vocabolario del modello.

    Esclude le stopword e le forme più corte di `min_len`, poi ordina per
    frequenza discendente.
    """
    frequenze = [
        (w, model.wv.get_vecattr(w, "count"))
        for w in model.wv.index_to_key
        if w not in stopwords and len(w) >= min_len
    ]
    frequenze.sort(key=lambda x: -x[1])
    return frequenze


def build_similarity_graph(
    model: Word2Vec,
    stopwords: set[str],
    n_words: int = 300,
    threshold: float = 0.5,
    min_len: int = 3,
) -> nx.Graph:
    """Costruisce il grafo di similarità coseno tra le `n_words` parole di
    contenuto più frequenti del modello.

    Un nodo per parola (con attributo `frequenza`); un arco fra due parole
    quando la loro similarità coseno nello spazio del modello è >= `threshold`.
    """
    frequenze = content_word_frequencies(model, stopwords, min_len)[:n_words]
    parole = [w for w, _ in frequenze]
    freq_di = dict(frequenze)

    vettori = np.array([model.wv[w] for w in parole])
    vettori_norm = vettori / np.linalg.norm(vettori, axis=1, keepdims=True)
    matrice_similarita = vettori_norm @ vettori_norm.T

    grafo = nx.Graph()
    for parola in parole:
        grafo.add_node(parola, frequenza=freq_di[parola])

    iu = np.triu_indices(len(parole), k=1)
    for i, j in zip(*iu):
        similarita = matrice_similarita[i, j]
        if similarita >= threshold:
            grafo.add_edge(parole[i], parole[j], weight=float(similarita))

    return grafo


def detect_communities(
    grafo: nx.Graph, seed: int = 42
) -> tuple[list[set[str]], dict[str, int], float]:
    """Community detection via Louvain.

    Returns:
        (comunita_ordinate, comunita_di, modularita): le comunità come liste
        di parole ordinate per dimensione decrescente, la mappa
        parola -> indice di comunità, e la modularità della partizione.
    """
    comunita = nx.algorithms.community.louvain_communities(grafo, weight="weight", seed=seed)
    modularita = nx.algorithms.community.modularity(grafo, comunita, weight="weight")
    comunita_ordinate = sorted(comunita, key=len, reverse=True)
    comunita_di = {w: i for i, gruppo in enumerate(comunita_ordinate) for w in gruppo}
    return comunita_ordinate, comunita_di, modularita


_PALETTE_COMUNITA = [
    "#4c72b0", "#c44e52", "#55a868", "#8172b2", "#ccb974", "#64b5cd",
    "#e08214", "#937860", "#da8bc3", "#8c8c8c", "#ccb974", "#17becf",
]


def render_similarity_graph(
    grafo: nx.Graph,
    comunita_di: dict[str, int],
    output_path: str | Path,
    title: str = "Grafo di similarità tra parole",
    top_always_labeled: int = 25,
) -> Path:
    """Scrive il grafo come pagina HTML interattiva (vis-network via `pyvis`).

    Zoom e pan sono nativi di vis-network. Le etichette invece non lo sono a
    comparsa progressiva: qui vengono aggiunte via uno script iniettato nella
    pagina che, all'evento `zoom` della rete, rivela via via più etichette
    (le parole più frequenti per prime) man mano che lo zoom aumenta — con
    300 nodi tutte le etichette visibili insieme sarebbero illeggibili.

    Ogni nodo è colorato secondo la comunità (Louvain) a cui appartiene e
    dimensionato secondo la frequenza della parola nel corpus. Il layout
    (force-directed) si congela non appena la stabilizzazione iniziale
    termina, così i nodi restano fermi durante l'esplorazione invece di
    continuare a muoversi.

    Returns:
        il `Path` del file HTML scritto.
    """
    output_path = Path(output_path)
    frequenze_ordinate = sorted(grafo.nodes(data="frequenza"), key=lambda x: -x[1])
    rango = {w: i for i, (w, _) in enumerate(frequenze_ordinate)}

    net = Network(
        height="850px", width="100%", bgcolor="#ffffff", font_color="#222222",
        notebook=False, cdn_resources="in_line",
    )
    net.force_atlas_2based(gravity=-45, spring_length=90, damping=0.9)

    for parola, attrs in grafo.nodes(data=True):
        freq = attrs["frequenza"]
        comunita = comunita_di.get(parola, -1)
        colore = _PALETTE_COMUNITA[comunita % len(_PALETTE_COMUNITA)] if comunita >= 0 else "#999999"
        etichetta_iniziale = rango[parola] < top_always_labeled
        net.add_node(
            parola,
            label=parola,
            title=f"{parola} — frequenza {freq} — comunità {comunita}",
            color=colore,
            size=float(5 + 3 * np.log1p(freq)),
            font={"size": 18, "color": "#222222" if etichetta_iniziale else "rgba(0,0,0,0)"},
        )

    for a, b, attrs in grafo.edges(data=True):
        net.add_edge(a, b, value=attrs["weight"], color="rgba(150,150,150,0.35)")

    net.set_options(json.dumps({
        "interaction": {"hover": True, "navigationButtons": False, "zoomView": True, "dragView": True},
        "physics": {"stabilization": {"iterations": 200}},
    }))

    html = net.generate_html(notebook=False)

    ordine_per_frequenza = [w for w, _ in frequenze_ordinate]
    script_zoom = f"""
<script type="text/javascript">
(function() {{
    var ordine = {json.dumps(ordine_per_frequenza)};
    var semprevisibili = {top_always_labeled};
    var totale = ordine.length;

    function scalaAConta(scale) {{
        if (scale < 0.5) return semprevisibili;
        if (scale < 0.9) return Math.min(totale, semprevisibili * 3);
        if (scale < 1.4) return Math.min(totale, semprevisibili * 8);
        return totale;
    }}

    function applicaSoglia(scale) {{
        var conta = scalaAConta(scale);
        var aggiornamenti = ordine.map(function(id, i) {{
            return {{id: id, font: {{color: i < conta ? "#222222" : "rgba(0,0,0,0)"}}}};
        }});
        network.body.data.nodes.update(aggiornamenti);
    }}

    network.once("stabilizationIterationsDone", function() {{
        applicaSoglia(network.getScale());
        network.setOptions({{physics: false}});  // congela il layout: niente più movimento dopo la stabilizzazione
    }});
    network.on("zoom", function(params) {{
        applicaSoglia(params.scale);
    }});
}})();
</script>
"""
    html = html.replace("</body>", script_zoom + "</body>", 1)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html, encoding="utf-8")
    return output_path
