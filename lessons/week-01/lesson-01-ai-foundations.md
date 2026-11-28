# Lesson 01 — AI Foundations

**Status:** Completed  
**Week:** 01

## Learning goals
- Distinguish AI, Machine Learning, Deep Learning, and Generative AI.
- Understand what a model is.
- Distinguish training from inference.
- Explain at a high level how LLMs generate text.

## Concepts

### AI, ML, DL, and GenAI
- **Artificial Intelligence (AI):** the broad field of building systems that perform tasks associated with intelligence.
- **Machine Learning (ML):** approaches where systems learn patterns from data instead of relying only on hand-written rules.
- **Deep Learning (DL):** a subset of ML using multi-layer neural networks to learn useful representations.
- **Generative AI:** systems that generate new content, such as text, images, audio, or video, based on patterns learned from data.

These categories overlap. A cat/dog classifier can be ML; if it uses a neural network, it is also DL. A language model chatbot is AI, deep learning, and generative AI.

### What is a model?
A model is a mathematical structure with learned parameters that can transform inputs into predictions or generated outputs. It is not the physical computer running it.

### Training vs inference
- **Training:** adjust parameters based on examples to learn patterns.
- **Inference:** use the trained parameters to produce a prediction or output.

### How an LLM generates text
An LLM generates text by repeatedly predicting a likely next token from the preceding context. This process continues token by token.

### Does ChatGPT always search the web?
No. A model can answer using what it learned during training and the context provided. Web search or other tools may be used when enabled and relevant, but they are not inherent to every answer.

## Learner's initial ideas and refinements
- Initial idea: AI might search online and then answer. Refinement: search is a tool, not the default underlying mechanism.
- Initial idea: models learn patterns/probabilities. This is a useful starting intuition.
- Initial idea: a PDF question-answer system might extract text and search keywords. Refinement for future: modern AI Q&A can use retrieval and semantic representations, not just exact keyword matches.

## Key takeaway
AI is a broad field; ML is one approach to AI; DL is ML with multilayer neural networks; GenAI generates content. Models learn during training and apply what they learned during inference.
