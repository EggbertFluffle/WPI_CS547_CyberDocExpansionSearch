# Preprocessing instructions

Before running the preprocessor, be sure to clone the raw corpus from Exploit-DB's gitlab using either `setup.sh` or `setup.bat`.

To start the model server accessed by preprocessing.py:
`llama-server -hf saidutta69/LFM2.5-8B-A1B-heretic:Q4_K_M -ngl 99 -c 8192 --port 8080 --reasoning off --reasoning-budget 0`

While running the model server, simply run with `python3 ./preprocess.py`.
