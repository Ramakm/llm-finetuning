# 12 Kubernetes and cloud

Checks the Kubernetes files against the official schemas, load-tests the server, and writes the autoscaler rule, a canary router and a release gate. Notes: pages 82-89.

Run it: `./run_all.sh 12` from the main folder, or open the notebook in Jupyter.
It needs: 01 and 02.

## Files

- `12_deploy.ipynb`
- `deploy/k8s.yaml`: two vLLM copies, a service and an autoscaler
- `deploy/Dockerfile`: the small CPU server
- `deploy/train.sky.yaml`: training on spot GPUs with SkyPilot

The files in `deploy/` have not been deployed. The notebook checks `k8s.yaml` only.

## Result

All 4 Kubernetes documents pass the schema check. The server answered 12 of 12 requests with 1, 4 and 12 users, at about 1 answer per second. The canary sent 86 of 1000 requests to the new model. The gate blocks the model of project 02: 68% is below the limit of 85%.
