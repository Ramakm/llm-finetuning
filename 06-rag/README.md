# 06 RAG

Searches 12 help pages with embeddings, measures recall, tries to tune the embedder, and answers from the page that was found. Notes: pages 45-50.

Run it: `./run_all.sh 06` from the main folder, or open the notebook in Jupyter.
It needs: nothing.

## Files

- `06_rag.ipynb`
- `policies.py`: the pages and the training and test questions

## Result

The right page is first for 11 of 12 questions and in the top 3 for all 12. Tuning the embedder gives 12 of 12, but one more question is too little proof, so the notebook keeps the original.

The limit for "I do not know" is rough: only a small gap separates a real question from an unrelated one.
