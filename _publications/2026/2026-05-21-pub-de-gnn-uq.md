---
title:          "Do Deep Ensembles Actually Capture Uncertainty in Graph Neural Networks?"
date:           2026-05-21 15:07:47 +0000
last_modified_at: 2026-12-13 00:00:00 +0000
selected:       true
pub_post:       'Pre-print, under review,'
pub_date:       "2026"

abstract: >-
    Deep ensembles are often assumed to work for graph neural networks, but across eight benchmarks they give only marginal gains over a single message-passing model. Those gains come mainly from averaging out optimization noise in point predictions, not from better uncertainty estimates. The reason is what we call epistemic collapse: independently trained networks converge to overly similar predictions, which removes the disagreement ensembles rely on. A bound on epistemic variance links this collapse to graph topology and the smoothing bias of message passing, hinting at the characteristics of both graph and model that lead to this collapse.

cover:          /assets/images/covers/de-gnn-pems-small.png
authors:
  - Pedro C. Vieira
  - Pedro Ribeiro
  - Viacheslav Borovitskiy
links:
  Code: https://github.com/PedrV/gnn-uq-inspector
  Paper: https://arxiv.org/abs/2605.22593
---
