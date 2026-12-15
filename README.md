# COMP576 Final Project
Final project for Rice University COMP 576: Intro to Deep Learning course.

## Study of Positional Encoding Methods vs. Generalization Tasks

This project examines the effect of various Positional Encoding (PE) methods across multiple generalization dimensions at a time, including the most common length generalization, a recently formulated distance generalization described by Gros & Nevermann in their paper, "Distance Generalization in Transformers: why bother with positional encoding?" (2026), and a newly defined axis we call "key-value" generalization, which extends from the ideas of Gros & Nevermann. The goal of this new generalization axis is to measure the extent to which Transformers rely on distances between key and value tokens for predictions, or whether specific key-value relationships are used to complete certain tasks. In other words, we theorize this newer generalization definition effectively assesses how well a model can "reason" through input sequences, which is specifically relevant in ambiguous natural language-based tasks.

We experiment with four different PE methods including:
* NoPE (baseline)
* APE
* Sinusoidal
* RoPE
* ALiBi

Our experiments were organized into four general stages. In Stage 1, we experiment with various model configurations and settings (e.g., number of heads, layers, and scheduler), to establish a baseline NoPE-based model appropriate for the scale of this project. In Stage 2, we use these model configurations and exchange NoPE with each of the four other listed methods to compare results. In Stage 3, we construct the Gros & Nevermann distance generalization tasks, as well as our newly proposed KV generalization task. Finally in Stage 4, we run experiments on all of the isolated and joint tasks on a baseline NoPE model, and then perform an experimental sweep across the other four PE methods on these tasks to compare results once more.

Each stage has a relevant top-level directory containing the source file(s) (with extension ".py") that construct the model, relevant tasks, and/or interfaces by which these assets can be called. Each directory also contains the corresponding notebook (with extension ".ipynb") where the source files are called, and where experiments are run.
