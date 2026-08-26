# Assistant RAG sur base documentaire interne

Assistant qui répond aux questions en s'appuyant **uniquement** sur une base
documentaire interne (7 documents fictifs en français), sans halluciner.

Pipeline : `chunking → indexation ChromaDB (sentence-transformers all-MiniLM-L6-v2)
→ retrieval top-k → prompt augmenté → génération via OpenRouter`.

## Structure

```
.
├── data/                      # Documents sources (.txt / .md, en français)
├── chroma_db/                 # Base vectorielle persistante (générée, ignorée par git)
├── .gitignore                 # Exclut venv, __pycache__, .env, chroma_db, data
├── .env                       # Clés API + modèle (à configurer, jamais commité)
├── indexer.py                 # Chunking + indexation ChromaDB
├── query.py                   # Retrieval + prompt augmenté + génération OpenRouter
├── test_questions.py          # Suite de 5 tests (3 présent / 2 absent) + tableau
├── main.py                    # ★ Point d'entrée interactif (à lancer)
└── requirements.txt           # Dépendances Python
```

## Installation (une seule fois)

```bash
# 1. Créer ou activer un environnement virtuel
python -m venv .venv
source .venv/bin/activate        # Linux / macOS
# .venv\Scripts\activate         # Windows

# 2. Installer les dépendances
pip install -r requirements.txt
```

> ⚠️ `requirements.txt` installe **torch** par défaut (paquets CUDA, plusieurs Go).
> Si vous n'avez pas de GPU, installez d'abord la version CPU (beaucoup plus légère) :
>
> ```bash
> pip install torch --index-url https://download.pytorch.org/whl/cpu
> pip install -r requirements.txt
> ```

Si vous disposez déjà d'un environnement pré‑configuré (ex. `myvenv`) :

```bash
source /home/txndry/myvenv/bin/activate
```

## Configuration

1. Créez un fichier `.env` à la racine (modèle fourni) :

```dotenv
OPENROUTER_API_KEY=sk-or-v1-...
MODEL_OPENROUTER=nvidia/nemotron-3.5-lightning:free
```

2. **Remplacez `OPENROUTER_API_KEY`** par votre propre clé OpenRouter.
   Le modèle LLM est lu depuis `MODEL_OPENROUTER` (modifiable à volonté).

## Lancement rapide

```bash
python main.py
```

Au premier lancement, la base est **indexée automatiquement** (les modèles
d'embedding se téléchargent la première fois). Choisissez ensuite dans le menu :

- **1** : ré-indexer les documents manuellement.
- **2** : poser des questions (mode dialogue).
- **3** : lancer la suite de tests (`test_questions.py`).
- **4** : quitter.

## Lancer les scripts séparément

```bash
python indexer.py                       # indexation seule
python query.py "Votre question ?"      # question unique (one-shot)
python test_questions.py                # suite de tests + tableau récapitulatif
```

## Notes

- `data/` et `chroma_db/` sont exclus de git (`.gitignore`) : après un `git clone`,
  la base est reconstruite automatiquement au lancement de `main.py`.
- La clé API ne doit **jamais** être commitée (`.env` est ignoré par git).
- Le système est conçu pour **ne pas halluciner** : si l'information est absente
  du contexte, le modèle le signale explicitement.
