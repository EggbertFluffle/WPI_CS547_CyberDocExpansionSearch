#!/bin/bash
#SBATCH -N 1
#SBATCH -n 8
#SBATCH --mem=64G
#SBATCH -J CS547-final
#SBATCH -p short
#SBATCH -t 2:00:00
#SBATCH --gres=gpu:1
#SBATCH -C RTX6000B
#SBATCH --open-mode=append

module load python
source ../../venv/bin/activate

# echo "RUNNING RAG"

# python rag_npy.py "how can someone get a shell by overflowing the mail program"


# echo "RUNNING DEEP EVAL WITH SINGLE QUERY"

# python rag_eval.py "how can someone get a shell by overflowing the mail program"

echo "RUNNING DEEP EVAL WITH XLSX FILE"

# python rag_eval.py "ExploitDB Search Examples.xlsx"
python rag_eval.py "test.xlsx"
echo "Done with XLSX FILE EVAL"
