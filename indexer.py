
import argparse
import os
import time
from pathlib import Path

import chromadb
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

# ---------------------------------------------------------------
# Constantes
# ---------------------------------------------------------------
# Emplacement du dossier contenant les documents sources.
DATA_DIR = Path(__file__).parent / "data"

# Emplacement du répertoire de persistance ChromaDB.
CHROMA_DIR = Path(__file__).parent / "chroma_db"

# Nom de la collection vectorielle dans ChromaDB.
COLLECTION_NAME = "documents_internes"

# Nom du modèle d'embedding (sentence-transformers, multilingue).
# all-MiniLM-L6-v2 est un bon compromis rapidité / qualité.
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# Taille par défaut d'un chunk, en caractères.
DEFAULT_CHUNK_SIZE = 600

# Chevauchement par défaut entre deux chunks consécutifs, en caractères.
DEFAULT_OVERLAP = 100


def load_documents(data_dir: Path) -> dict[str, str]:
    """
    Lit tous les fichiers texte du dossier `data_dir`.

    Chaque fichier `.txt` (ou assimilé, cf. `extensions`) est lu et son
    contenu est conservé dans un dictionnaire indexé par le nom du fichier.

    :param data_dir: chemin du dossier contenant les documents sources.
    :return: dictionnaire {nom_de_fichier: contenu_texte}.
    """
    documents: dict[str, str] = {}
    # Extensions de fichiers considérées comme des documents texte.
    extensions = {".txt", ".md"}

    for fichier in sorted(data_dir.iterdir()):
        if fichier.suffix.lower() not in extensions:
            continue
        with fichier.open("r", encoding="utf-8") as fh:
            documents[fichier.name] = fh.read()
        print(f"  → document chargé : {fichier.name}")

    if not documents:
        raise FileNotFoundError(
            f"Aucun document texte trouvé dans le dossier {data_dir}."
        )

    return documents


def chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """
    Découpe un texte brut en chunks de taille `chunk_size` avec un
    recouvrement de `overlap` caractères entre deux chunks consécutifs.

    Détails de l'algorithme :
    - Le texte est avancé chunk par chunk avec un pas de (chunk_size - overlap).
    - Une coupure s'opère sur le dernier espace pour ne pas trancher un mot
      au milieu (recherche d'un saut de ligne ou d'un espace précédent).
    - Le dernier morceau de texte résiduel est ajouté même s'il est plus court.

    :param text: texte complet d'un document.
    :param chunk_size: longueur cible d'un chunk en caractères.
    :param overlap: nombre de caractères partagés entre chunks consécutifs.
    :return: liste des chunks produits.
    """
    if overlap >= chunk_size:
        raise ValueError("le chevauchement doit être strictement inférieur à la taille de chunk.")

    step = chunk_size - overlap
    text = text.strip()
    if not text:
        return []

    chunks: list[str] = []
    start = 0
    length = len(text)

    while start < length:
        end = min(start + chunk_size, length)

        # Tente une coupure propre sur un saut de ligne ou un espace,
        # uniquement si on n'a pas déjà atteint la fin du texte.
        if end < length:
            # Cherche le dernier "cut" (<- 50 dernier caractères) pour éviter de couper un mot.
            window = text[start:end]
            # Position du dernier séparateur dans la fenêtre courante.
            cut = max(window.rfind("\n"), window.rfind(" "))
            if cut > chunk_size // 2 and cut != -1:
                end = start + cut

        chunks.append(text[start:end].strip())
        if end >= length:
            break

        # On avance de `step` pour produire le chevauchement.
        start += step

    return chunks


def indexer_documents(documents: dict[str, str], chunk_size: int, overlap: int) -> None:
    """
    Charge le modèle d'embedding, crée/ouvre la collection ChromaDB et
    indexe tous les chunks de tous les documents.

    :param documents: dictionnaire {nom_de_fichier: contenu}.
    :param chunk_size: taille des chunks.
    :param overlap: chevauchement entre chunks.
    """
    # --- Modèle d'embedding ---------------------------------------------
    print(f"\nChargement du modèle d'embedding : {EMBEDDING_MODEL} …")
    modele = SentenceTransformer(EMBEDDING_MODEL)

    # --- Client ChromaDB persistant -------------------------------------
    # Le répertoire de stockage est créé automatiquement par ChromaDB.
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection = client.get_or_create_collection(name=COLLECTION_NAME)

    # --- Découpage en chunks --------------------------------------------
    print(f"Découpage en chunks (taille={chunk_size}, chevauchement={overlap})…")
    ids: list[str] = []
    metadatas: list[dict] = []
    texts: list[str] = []

    id_counter = 0
    for nom_fichier, contenu in documents.items():
        chunks = chunk_text(contenu, chunk_size, overlap)
        for idx, chunk in enumerate(chunks):
            # Identifiant unique du chunk : <fichier>::<index>
            ids.append(f"{nom_fichier}::{idx}")
            metadatas.append({"source": nom_fichier, "chunk_index": idx})
            texts.append(chunk)
            id_counter += 1

        print(f"  → {nom_fichier} : {len(chunks)} chunks")

    print(f"\nTotal : {len(texts)} chunks à indexer.")

    # --- Génération des embeddings et insertion --------------------------
    # Par paquets de 64 pour limiter l'usage mémoire et suivre la progression.
    batch_size = 64
    for i in tqdm(range(0, len(texts), batch_size), desc="Indexation ChromaDB"):
        batch_texts = texts[i : i + batch_size]
        embeddings = modele.encode(batch_texts, normalize_embeddings=True).tolist()
        collection.add(
            ids=ids[i : i + batch_size],
            embeddings=embeddings,
            documents=batch_texts,
            metadatas=metadatas[i : i + batch_size],
        )

    print(f"\n✔ Indexation terminée : {len(texts)} chunks dans la collection '{COLLECTION_NAME}'.")
    print(f"  Base persistée dans : {CHROMA_DIR}")


def main() -> None:
    """Point d'entrée du script d'indexation."""
    parser = argparse.ArgumentParser(description="Indexation des documents internes dans ChromaDB.")
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=DEFAULT_CHUNK_SIZE,
        help=f"Taille d'un chunk en caractères (défaut : {DEFAULT_CHUNK_SIZE}).",
    )
    parser.add_argument(
        "--overlap",
        type=int,
        default=DEFAULT_OVERLAP,
        help=f"Chevauchement entre chunks en caractères (défaut : {DEFAULT_OVERLAP}).",
    )
    args = parser.parse_args()

    # Le dossier data ne doit pas contenir de fichiers créés par le processus.
    load_dotenv()  # charge les variables d'environnement (non utilisées ici, mais bonne pratique).

    print("=== INDEXATION RAG — Documents internes ===\n")
    debut = time.perf_counter()

    print("Chargement des documents…")
    documents = load_documents(DATA_DIR)

    indexer_documents(documents, args.chunk_size, args.overlap)

    duree = time.perf_counter() - debut
    print(f"\nDurée totale : {duree:.2f} s")


if __name__ == "__main__":
    main()
