import pandas as pd
import matplotlib.pyplot as plt

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# -----------------------------
# 1. Load Dataset
# -----------------------------

data = pd.read_csv("DATA/resumes.csv")

print("Resume Screening Dataset")
print(data.head())

# -----------------------------
# 2. Data Information
# -----------------------------

print("\nDataset Information:")
print(data.info())

print("\nMissing Values:")
print(data.isnull().sum())

# -----------------------------
# 3. Combine Resume and Job Description
# -----------------------------

documents = (
    data["Resume"].fillna("")
    + " "
    + data["Job_Description"].fillna("")
)

# -----------------------------
# 4. TF-IDF Vectorization
# -----------------------------

vectorizer = TfidfVectorizer(
    stop_words="english"
)

tfidf_matrix = vectorizer.fit_transform(documents)

# -----------------------------
# 5. Calculate Similarity
# -----------------------------

similarity_matrix = cosine_similarity(tfidf_matrix)

scores = []

for i in range(len(data)):
    # Compare each resume with its corresponding job description
    resume_vector = vectorizer.transform([data.loc[i, "Resume"]])
    job_vector = vectorizer.transform([data.loc[i, "Job_Description"]])

    similarity = cosine_similarity(
        resume_vector,
        job_vector
    )[0][0]

    score = similarity * 100
    scores.append(score)

data["Match Score"] = scores

# -----------------------------
# 6. Display Results
# -----------------------------

results = data[["Name", "Match Score"]].sort_values(
    by="Match Score",
    ascending=False
)

print("\nResume Matching Results")
print("-----------------------------")
print(results.to_string(index=False))

# -----------------------------
# 7. Best Candidate
# -----------------------------

best_candidate = results.iloc[0]

print("\nBest Candidate")
print("-----------------------------")
print("Name:", best_candidate["Name"])
print(f"Match Score: {best_candidate['Match Score']:.2f}%")

# -----------------------------
# 8. Visualization
# -----------------------------

plt.figure(figsize=(10, 6))

plt.bar(
    results["Name"],
    results["Match Score"]
)

plt.title("Resume Match Scores")
plt.xlabel("Candidate")
plt.ylabel("Match Score (%)")

plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig("Screenshots/resume_match_scores.png")

plt.show()