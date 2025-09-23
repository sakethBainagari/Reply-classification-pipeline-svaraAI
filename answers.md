# SvaraAI Assignment: Strategic Questions & Answers

## Question 1: Limited Data Scenario
**If you only had 200 labeled replies, how would you improve the model without collecting thousands more?**

With only 200 samples, I'd focus on data augmentation through back-translation and GPT-based paraphrasing to create synthetic variations, then leverage transfer learning with pre-trained models like DistilBERT that already understand language patterns. Active learning would help by having the model identify the most uncertain unlabeled samples for manual annotation, maximizing the value of each new labeled example.

## Question 2: Bias and Safety
**How would you ensure your reply classifier doesn't produce biased or unsafe outputs in production?**

I'd implement fairness testing across demographic groups and communication styles, with regular audits using metrics like demographic parity to catch discriminatory patterns. The training data would need diverse representation, and I'd add human-in-the-loop validation for low-confidence predictions to prevent automated decisions on ambiguous cases.

## Question 3: LLM Prompt Design
**Suppose you want to generate personalized cold email openers using an LLM. What prompt design strategies would you use to keep outputs relevant and non-generic?**

I'd use context-rich prompting by incorporating specific details like company information, recent news, and prospect roles, combined with few-shot examples of personalized emails. Chain-of-thought prompting would help the LLM analyze prospects before crafting messages, while constraint-based requirements ensure specific personalization elements are included.

