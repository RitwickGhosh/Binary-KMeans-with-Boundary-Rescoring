# Binary K-Means with Boundary Rescoring

Code for the paper:

> **Binarizing Text Embeddings for K-Means Clustering: Boundary Rescoring and the Speed–Quality–Storage Trade-Off**
> Ritwick Ghosh (NDTV)
> *Accepted at KDD 2027, Research Track (Cycle 1)*

## Status

The paper has been accepted at KDD 2027. Code, scripts and instructions to reproduce the results will be released in this repository soon.

## Overview

The paper studies K-Means clustering on 1-bit binarized text embeddings. Binarization makes clustering faster and cuts storage by 32×, but most of the quality loss comes from points near cluster boundaries. Boundary rescoring reassigns the lowest-margin points using a higher-precision copy of the embeddings. The margin identifies these points without needing a query or labels, which recovers most of the quality lost to binarization.

## Citation

The BibTeX entry will be added once the proceedings are published.

## Contact

Ritwick Ghosh — ritwickghosh2000@gmail.com
