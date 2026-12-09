# CS 547: Cybersecurity Search Utilizing Document Expansion and RAG

Team: Nathan Poch, Harrison DiAmbrosio, Duncan Farquharson, Sai Teja Sunku

Project Website: [https://eggbertfluffle.github.io/WPI_CS547_CyberDocExpansionSearch/](https://eggbertfluffle.github.io/WPI_CS547_CyberDocExpansionSearch/)

# Project Description

Our tool is a web-based search system that navigates the same corpus of exploit vulnerability documents as Exploit-DB. Every exploit document in the corpus has been expanded to contain further context like a summary and key words that will help the user understand the vulnerability without significant prior knowledge. We used Retrieval Augmented Generation (RAG) to retrieve documents based on the relevancy to the user’s query. The top 5 results are posted in a user-friendly list to the web frontend with added context.

# How to run

The project is split up into 3 sections: `preprocessing`, `indexing`, and `rag-pipeline`. These are found in their respective directories under `./engine`. Each directory contians instructions on how to run their respective sections contained in the README.md file. Any `setup.sh` or `setup.bat` scripts should be run from within their respective section directories, not from the project root.
