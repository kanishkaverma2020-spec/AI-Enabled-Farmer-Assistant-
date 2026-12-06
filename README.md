# Kisan Mitra - run it yourself
1. Install Python 3.10+, then:  pip install -r requirements.txt
2. Get a token at huggingface.co/settings/tokens (Read access is enough).
3. Set it (never write it in a file you share):
   Windows (cmd):  set HF_TOKEN=hf_your_token_here
   Mac/Linux:      export HF_TOKEN=hf_your_token_here
4. python app.py   then open http://127.0.0.1:5000
5. Phone on same Wi-Fi: open http://<laptop-ip>:5000
Public link: deploy to Render / PythonAnywhere, add HF_TOKEN as an environment variable there.
If a model fails, change TEXT_MODEL / VISION_MODEL (env vars) to another one from huggingface.co/models?inference_provider=all
