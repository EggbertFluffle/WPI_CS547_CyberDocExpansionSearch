@echo off

curl -fL -o ..\indexing\embeddings.npy https://eggbert.xyz/files/embeddings.npy || exit /b 1
curl -fL -o ..\indexing\chunks.tsv https://eggbert.xyz/files/chunks.tsv || exit /b 1
