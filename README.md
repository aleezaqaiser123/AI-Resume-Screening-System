# AI Resume Screening System

## Project Overview

The AI Resume Screening System is a Machine Learning project that evaluates resumes against job descriptions and calculates a resume match score.

This project was developed as part of a Data Science internship to demonstrate text processing, feature extraction, similarity analysis, data visualization, and machine learning techniques.

## Objective

The objective of this project is to automatically compare candidate resumes with job requirements and identify the candidates whose skills best match the given job descriptions.

## Dataset

The dataset contains 8 candidate records with the following features:

- Name
- Resume
- Job Description

The Resume column contains candidate skills and experience, while the Job Description column contains the required skills for the position.

## Methodology

The project uses **TF-IDF Vectorization** to convert resume and job description text into numerical features.

**Cosine Similarity** is then used to calculate the similarity between the candidate's resume and the job requirements.

The similarity score is converted into a percentage to produce the final **Match Score**.

## Results

The system successfully evaluated 8 candidates.

### Top Candidates

| Candidate | Match Score |
|---|---:|
| Maham Noor | 90.29% |
| Hamza Shah | 86.60% |
| Hassan Malik | 82.86% |
| Ayesha Khan | 79.94% |
| Ali Raza | 68.38% |
| Zainab Fatima | 62.91% |
| Sara Ahmed | 59.66% |
| Usman Ali | 38.64% |

### Best Candidate

**Maham Noor**

**Match Score: 90.29%**

## Visualization

The project generates a bar chart showing the resume match scores for all candidates.

The visualization is saved as:

`screenshots/resume_match_scores.png`

## Technologies Used

- Python
- Pandas
- Scikit-learn
- Matplotlib
- TF-IDF
- Cosine Similarity

## Project Structure

```text
AI-Resume-Screening-System/
│
├── DATA/
│   └── resumes.csv
│
├── Screenshots/
│   └── resume_match_scores.png
│
├── resume_screening.py
├── requirements.txt
└── README.md
## How to Run

Install the required libraries:

```bash
py -m pip install -r requirements.txt
