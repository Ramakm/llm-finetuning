# 05 OpenAI-style serving

Serves the merged model behind `/v1/chat/completions` and calls it with curl, the OpenAI client and LangChain. Notes: pages 40-44.

Run it: `./run_all.sh 05` from the main folder, or open the notebook in Jupyter.
It needs: 02.

## Files

- `05_openai_api.ipynb`
- `serve/app.py`: the server, with API keys, streaming, a health check and limits on message and answer length

## Result

The answers through HTTP score the same as in-process (65%), and 20 of 20 texts are identical. A wrong key, a wrong model name, too many tokens and a huge message are refused with 401, 404, 422 and 413. When a client hangs up, the server stops generating.
