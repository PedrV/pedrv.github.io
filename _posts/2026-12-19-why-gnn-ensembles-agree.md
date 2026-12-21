---
layout: blog_post
title: 'Why Do the Members of a GNN Ensemble Agree? An Interactive Tour'
# When publishing: move this file to _posts/ with the publication date in its name, and set date and permalink to match.
date: 2026-12-19
permalink: /posts/2026/12/19/why-gnn-ensembles-agree/
mathjax: true
interactive: true
tags:
  - deep-ensembles
  - message-passing-neural-networks
  - uncertainty
  - interactive
---

<div class="highlight-note-posts">
    <strong>Note:</strong> This post accompanies the paper <a href="https://arxiv.org/abs/2605.22593">Do Deep Ensembles Actually Capture Uncertainty in Graph Neural Networks?</a> and focuses on its Section 6 and Appendix F. The three figures below are live and run in your browser when you scroll to them. The first is a toy model; the other two train small networks, and every number they print is computed from those networks.
</div>

In the [summary of the paper]({{ site.baseurl }}{% post_url 2026-12-13-de-gnn-uq %}) we saw that the members of a deep ensemble (DE) of graph neural networks barely disagree. Across the datasets we study, the epistemic part of the predictive uncertainty is between one hundredth and one tenth of the aleatoric part, while Kendall and Gal report an epistemic part about five times the aleatoric one for in-distribution regression in computer vision. We call this *epistemic collapse*. This post is about why it happens. We first look at what disagreement buys an ensemble, then at a bound that limits how much smooth predictors can disagree, and finally at where on a graph the remaining disagreement can live.

# What disagreement buys an ensemble

A DE for regression trains $$M$$ copies of the same network from different random initialisations. Member $$m$$ predicts a mean $$\mu_m(x)$$ and a variance $$\sigma^2_m(x)$$. The ensemble predicts the average mean $$\mu(x) = \frac{1}{M}\sum_m \mu_m(x)$$ with the variance of the mixture of the members' Gaussians,

$$
\sigma^2(x) = \underbrace{\frac{1}{M}\sum_{m=1}^M \sigma^2_m(x)}_{\text{aleatoric}} + \underbrace{\frac{1}{M}\sum_{m=1}^M \bigl(\mu_m(x) - \mu(x)\bigr)^2}_{\text{epistemic}}.
$$

Compared with one member, the ensemble therefore changes three things: (1) it averages the means, (2) it averages the variances, and (3) it adds the members' disagreement to the variance. To see which of them produces the gain, the paper compares the DE with two constructed baselines that keep the averaged mean but drop the disagreement: DE-R uses a single member's variance (averaging the resulting negative log-likelihoods, NLLs, over the members), and DE-A uses the aleatoric term alone. Going from one member to DE-R measures step 1, from DE-R to DE-A step 2, and from DE-A to the DE step 3. Neither baseline contains any epistemic variance: the decomposition above meets them only through its aleatoric term, which DE-A uses as it is. So when DE-A comes close to the DE, the epistemic term adds little; that does not make DE-A, or DE-R, a measure of epistemic uncertainty.

The figure below measures the three steps on a toy model in which each member's error is partly shared with all other members and partly its own; only the second part makes the members disagree. Two settings matter most: the share $$c$$ of each member's error that all members share, and the share $$\gamma$$ of its own error that each member's variance head expects. The figure opens as a tour of four steps, each of which changes one setting, and the values before the change stay on the chart as gray marks.

{% include interactive/de-decomposition.html %}

The tour starts with members that disagree and overconfident heads ($$c = 0.5$$, $$\gamma = 0$$), where all three steps help. Sharing more of the error ($$c = 0.9$$) leaves each member's error just as large, but averaging the means then gains much less, while the disagreement keeps most of its gain: the heads expect none of their member's error, so even a small spread fills part of the missing variance. Once the heads expect their own error ($$\gamma = 1$$), the disagreement stops helping, and the toy resembles what the paper finds for graph ensembles: a small epistemic/aleatoric ratio, a small likelihood ratio, and DE-A as good as the DE. With identical members ($$c = 1$$), only the averaging of the noisy variance heads is left. After the tour, every setting can be changed freely.

On real graphs the paper finds the collapsed picture. On Artnetviews and QM9-5%, DE-A recovers essentially all of the DE's NLL gain over a single model and DE-R about 80%. On the heterophilous Chameleon, DE-A recovers about 80% and DE-R about 60%. Except on Chameleon, the disagreement contributes at most a few percent of the gain, which comes mainly from averaging the members' means, and the rest from averaging their aleatoric variances.

# Smoothness limits the disagreement

Why would independently initialised GNNs agree? Message passing builds each node's prediction from its neighbours, and its smoothing bias makes the predictions at neighbouring nodes similar. We measure how much a vector $$z \in \mathbb{R}^n$$ on the $$n$$ nodes changes across edges with its *Dirichlet energy*

$$
\mathcal{E}(z) = z^\top L z = \sum_{\{i,j\} \in E} (z_i - z_j)^2,
$$

where $$L = D - A$$ is the combinatorial graph Laplacian, as in the paper's appendix. On a path with three nodes carrying the values $$(0, 1, 3)$$, the energy is $$(0-1)^2 + (1-3)^2 = 5$$.

Let $$S$$ be the training nodes, which we call *anchors*, with labels $$y_s$$, and let every connected component of the graph contain at least one anchor. A network with trained weights $$w$$ predicts the vector $$f_w \in \mathbb{R}^n$$. Randomness in initialisation and training makes $$w$$, and hence $$f_w$$, random, and the members of a DE are independent draws of $$f_w$$. The paper makes two assumptions.

1. Predictions are smooth in expectation: $$\mathbb{E}_w[\mathcal{E}(f_w)] \le \rho$$. We call $$\rho$$ the *energy budget*.
2. Predictions fit the anchors: $$\mathbb{E}_w[(f_w(s) - y_s)^2] \le \varepsilon_s^2$$ for every anchor $$s$$.

Section 6 of the paper uses one error $$\varepsilon$$ for all anchors; Appendix F allows a different $$\varepsilon_s$$ for each anchor, and that is the version we use here. Under these assumptions, the total epistemic variance $$V_{\text{epi}} = \sum_v \operatorname{Var}_w(f_w(v))$$ satisfies

$$
V_{\text{epi}} \le \inf_{\alpha > 0} \frac{\rho - \mathcal{E}_{\min} + \alpha \sum_{s \in S} \varepsilon_s^2}{\lambda_\alpha}.
$$

Two graph quantities appear. The *minimal fit energy* $$\mathcal{E}_{\min}$$ is the least energy any vector needs to fit the anchors within the errors $$\varepsilon_s$$. The *anchored spectral gap* $$\lambda_\alpha$$ is the smallest value of $$\mathcal{E}(x) + \alpha \sum_{s \in S} x_s^2$$ over vectors $$x$$ of unit length, and it is small when some nodes are poorly connected to the anchors. If the members fit the anchors exactly, letting $$\alpha \to \infty$$ gives $$V_{\text{epi}} \le (\rho - \mathcal{E}_{\min}) / \lambda_U$$, where $$\lambda_U$$ is the smallest eigenvalue of $$L$$ restricted to the non-anchor nodes.

The proof follows a short chain. Write a member's prediction as the mean prediction plus a deviation, $$f_w = \bar f + e$$ with $$\bar f = \mathbb{E}_w[f_w]$$. Because the deviations average to zero, the energies add up: $$\mathbb{E}_w[\mathcal{E}(f_w)] = \mathcal{E}(\bar f) + \mathbb{E}_w[\mathcal{E}(e)]$$. The mean also fits the anchors within $$\varepsilon_s$$, so $$\mathcal{E}(\bar f) \ge \mathcal{E}_{\min}$$, which leaves the deviations at most the *spare energy* $$\rho - \mathcal{E}_{\min}$$. The deviations are also small on the anchors, $$\mathbb{E}_w[e_s^2] \le \varepsilon_s^2$$. A vector that is small on the anchors and has little energy cannot be large anywhere, unless some nodes are poorly connected to the anchors: this is a Poincaré inequality, and $$\lambda_\alpha$$ is its constant.

The figure below is a live version of Figure 5 of the paper (a path graph with 100 nodes, and ensembles of an MLP and of GCNs of different depth), with its own small networks trained in your browser. Each node gets 16 random features that carry no information, so between the anchors only the graph can tell a network what to predict. The members are treated as the distribution over trained weights: every expectation above becomes an average over the members, so the inequality holds exactly for the networks we see, and the figure prints each of its terms.

{% include interactive/path-ensemble.html %}

Things to try. Start with the MLP: its members fit every anchor, yet their energy is more than a hundred times the minimal fit energy, and the spare energy goes into disagreement. Switch to the 1-layer GCN, which is the same network with one neighbourhood-averaging step added: the energy budget drops about four times and the disagreement roughly halves. With 4 layers both shrink again. Then reduce the anchors to 3: $$\lambda_U$$ falls about tenfold, and for every model both the bound and the measured disagreement grow.

Why should message passing keep $$\rho$$ small? For an $$l$$-layer GCN with ReLU activations and no biases, Cai and Wang show that the energy of the node representations after $$l$$ layers is $$\mathcal{O}((s\bar\lambda)^l)$$, where the energy is measured with the augmented normalised Laplacian (the normalised Laplacian of the graph with self-loops added). Here $$s$$ bounds the squared spectral norms of the weight matrices and $$\bar\lambda < 1$$ depends only on the graph, so the energy shrinks with depth whenever $$s\bar\lambda < 1$$. Results of this kind were developed to study *over*smoothing, where the representations of different nodes become indistinguishable after many layers. The bound needs much less than that: a moderate energy budget at realistic depth, where smoothing is known to help. This supports the first assumption for message passing, but it does not guarantee a small $$\rho$$, because $$s$$ depends on training (although recent results suggest that it generally stays small for message-passing models).

# Where the members can still disagree

The bound has $$\lambda_\alpha$$ in its denominator ($$\lambda_U$$ for exact fit), so it is large when $$\lambda_\alpha$$ is small. The Poincaré inequality from the proof above says when that happens, and its classical, continuous version gives the intuition. Think of a guitar string of length $$\ell$$, pinned at both ends, whose height at position $$x$$ is $$u(x)$$. Up to a constant, the energy stored in the stretched string is $$\int_0^\ell u'(x)^2\,dx$$: it measures how steeply the string slopes, not how high it is. But a string pinned at its ends cannot rise without sloping, so a high string must store energy. The Poincaré inequality makes this precise:

$$
\int_0^\ell u(x)^2\,dx \;\le\; \Bigl(\frac{\ell}{\pi}\Bigr)^2 \int_0^\ell u'(x)^2\,dx.
$$

A short string cannot rise much for a given energy; a long one can, because it has room to climb gently. The shape that rises most for its energy, and turns the inequality into an equality, is the half sine wave $$\sin(\pi x / \ell)$$, the shape of the string's lowest note.

On a graph, the anchors are the pins and the Dirichlet energy is the string's energy: each edge contributes the squared difference across it, a discrete slope. A vector $$x$$ that is zero on every anchor satisfies $$\sum_v x_v^2 \le \mathcal{E}(x) / \lambda_U$$, so $$1/\lambda_U$$ plays the role of $$(\ell/\pi)^2$$. It is large when some nodes are poorly connected to the anchors, either far from them or reached through only a few edges. There, a vector has room to climb gently, and it can become large at little energy cost. The vector that rises most for its energy is the eigenvector that belongs to $$\lambda_U$$, and we call it the *weakest mode*. On a path, the weakest mode between two anchors is exactly the string's half sine wave, sampled at the nodes. When the members fit the anchors only approximately, $$\lambda_\alpha$$ plays the same role, with the pins replaced by springs that get stiffer as $$\alpha$$ grows.

The weakest mode also shows that the bound cannot be improved. Take two members that fit the anchors exactly. Both start from the smoothest function that fits the anchors; one adds the weakest mode and the other subtracts it, like a string plucked up or down, scaled so that each member uses up the whole energy budget. Both members satisfy the two assumptions, and their disagreement is exactly the bound.

The figure below shows the weakest mode on small two-dimensional graphs. It can also train ensembles of 8 MLPs or 8 GCNs on the same graph and colour each node by how much the members disagree there (their standard deviation).

{% include interactive/graph-anchors.html %}

Things to try. In *Two rooms*, every anchor sits in the left room, and the weakest mode piles up in the right one; click a node in the right room and $$\lambda_U$$ grows by a factor between 5 and 34, depending on the node. Compare *MLP disagreement* with *GCN disagreement*: the MLP's members disagree about equally near and far from the anchors, while the GCN's members disagree three to four times less, in smooth patches, and more far from the anchors. The bound is a ceiling, not a prediction: adding an anchor in the right room lowers the GCN's bound for every choice of node, but the measured disagreement rises for most of them.

# How tight is the bound on real graphs?

Appendix F of the paper evaluates the bound on the trained ensembles of the five node-level benchmark datasets.

| Dataset | Measured $$V_{\text{epi}}$$ | Theorem bound | Bound / measured | Disagreement share of $$\rho$$ |
|---|---:|---:|---:|---:|
| Cora | 12.8 | 32,113 | 2,511× | 3.0% |
| CiteSeer | 7.4 | 20,852 | 2,814× | 2.0% |
| Chameleon | 83.2 | 30,713 | 369× | 11.7% |
| Tolokers2 | 37.5 | 299,598 | 7,987× | 3.4% |
| Artnetviews | 958.6 | 1,330,917 | 1,388× | 2.1% |

The bound exceeds the measured disagreement by a factor of roughly 400 to 8,000. That is expected: the bound uses no information about training dynamics, so it holds for any smooth predictors that fit the anchors and is not expected to be numerically tight for trained ensembles. The gap does not mean that the bound is loose, though. Under its assumptions it cannot be improved, since the two members built from the weakest mode attain it. Two relaxations separate that worst case from trained ensembles. First, the bound lower-bounds the energy of the ensemble mean by $$\mathcal{E}_{\min}$$, the energy of the smoothest vector that fits the anchors, whereas an accurate ensemble mean is much rougher than that; using the measured disagreement energy instead accounts for a factor of 6 to 39. Second, $$\lambda_\alpha$$ is set by the worst-connected region of the graph, and the bound is attained only if all of the disagreement concentrates there, whereas the disagreement of trained members is spread across the whole graph; this accounts for a further factor of 46 to 330.

The last column is the more telling one: it is the share of the members' energy that comes from disagreement, $$\mathbb{E}_w[\mathcal{E}(e)] / \rho$$. On the homophilous graphs, disagreement accounts for only 2% to 3.4% of the members' energy: the members change their predictions across the same edges in nearly identical ways, an edge-level view of epistemic collapse. On the heterophilous Chameleon the share is 11.7%, and the bound is correspondingly closest, consistent with weaker epistemic collapse under heterophily.

# What the bound does not say

The bound covers node-level tasks only; the graph-level datasets in the paper (QM9 and MolHIV) are outside its scope. It does not model training dynamics: it limits how much smooth predictors that fit the anchors *can* disagree, not how much a training run will make them disagree. So it cannot by itself explain why a Bayesian GCN beats a DE of the same family on PEMS. The explanation the paper suggests is that DE members converge to different optima that implement nearly the same function, whereas the Bayesian GCN samples weights around one optimum and spreads its predictions within the limit set by the bound. Finally, heterophily can raise the energy budget well above the minimal fit energy, which raises the ceiling, but a higher ceiling permits more disagreement without forcing it. The paper regards this as a plausible mechanism for the weaker collapse on Chameleon, not as a direct consequence of the theorem.

# The takeaway

The smoothing bias of message passing helps on homophilous graphs, and our bound links it to epistemic collapse: members whose predictions are smooth over the graph and fit the training nodes can disagree much only if they have energy to spare or some nodes are poorly connected to the training nodes. In practice, standard DEs of GNNs multiply training and inference costs but mostly average out optimisation noise. If training cost matters, a single GNN captures nearly the same uncertainty as the DE on most of the paper's datasets. If only inference cost matters, training several seeds and keeping the best on validation comes close to the DE on some datasets, at the inference cost of a single model. And if better uncertainty is needed, it is worth looking beyond standard DEs: on PEMS, a Bayesian GCN beats the trivial baseline and a graph Gaussian process performs best, so the smoothing bias limits, but does not altogether preclude, useful epistemic uncertainty in GNNs.

<details>
<summary><strong>How the figures are computed</strong></summary>
<p>
The networks are tiny and run in plain JavaScript: 16 random Gaussian features per node, hidden width 32, ReLU, Glorot initialisation and full-batch Adam (learning rate 0.01) on the squared error at the anchors, until the mean squared error falls below 10<sup>-5</sup> (or for at most 3,000 steps on the path and 2,500 on the two-dimensional graphs). A <em>k</em>-layer GCN has <em>k</em> message-passing layers (symmetric normalisation with self-loops) and a linear readout, and the 2-layer MLP has the same layers without the neighbourhood averaging. The members differ only in their initialisation. The terms of the bound use dense linear algebra. Each smallest eigenvalue is certified from below with a Cholesky factorisation, and the minimal fit energy comes from projected gradient descent with a certified lower bound, so the printed bound stays valid. On the same predictions, the printed terms match the paper's own implementation to within 10<sup>-5</sup> relative (the bound itself to within about 10<sup>-8</sup>), and the training matches PyTorch Geometric to rounding error. The toy ensemble in the first figure has five members by default and averages over 4,000 test inputs with fixed random draws; changing a setting keeps the draws, so the comparisons between settings are not blurred by fresh noise. The source is in <a href="https://github.com/PedrV/pedrv.github.io/tree/main/assets/js/interactive">assets/js/interactive</a>.
</p>
</details>
