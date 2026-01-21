# TIES Research Dashboard

**Topological Inference for Embedding Spaces**

A visual exploration of character complexity in the Mahabharata through BERT Topology.

## 🎯 About

This dashboard presents the results of our research paper accepted at **ICRCICN 2025 (IEEE)**. We apply Topological Data Analysis (TDA) to BERT embeddings to reveal the hidden complexity of literary characters.

## 🚀 Live Demo

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://your-app-url.streamlit.app)

## ✨ Features

- **Character Analysis**: Compare topological signatures of 5 Mahabharata characters
- **Layer Explorer**: Visualize how complexity evolves across BERT's 12 layers
- **Statistical Results**: Interactive display of ANOVA, correlations, and effect sizes
- **Methodology**: Visual explanation of the TIES algorithm

## 📊 Key Findings

| Metric | Value | Interpretation |
|--------|-------|----------------|
| ANOVA F | 4.457 | Characters significantly differ (p=0.0034) |
| H₁ Correlation | r=0.813 | Strong layer-complexity relationship |
| H₂ Correlation | r=0.820 | Consistent across features |
| Robustness | 90.1/100 | Results are stable |

## 👥 Authors

- **Apurba Paul** - IEM, SUEM
- **Anupam Rana** - IEM, SUEM  
- **Ishan Chattopadhaya** - IEM, SUEM
- **Dipankar Das** - Jadavpur University

## 🛠️ Local Development

```bash
pip install -r requirements.txt
streamlit run app.py
```

## 📄 Citation

```bibtex
@inproceedings{paul2025ties,
  title={TIES: Topological Inference for Embedding Spaces},
  author={Paul, Apurba and Rana, Anupam and Chattopadhaya, Ishan and Das, Dipankar},
  booktitle={ICRCICN 2025},
  year={2025},
  organization={IEEE}
}
```

---
*Built with ❤️ and topology*
