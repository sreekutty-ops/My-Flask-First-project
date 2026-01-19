Student Name : Sreelakshmi Thalodil Sunilkumar
Student Number : s4146925


OneDrive Link:https://rmiteduau-my.sharepoint.com/:f:/r/personal/s4146925_student_rmit_edu_au/Documents/s4146925?csf=1&web=1&e=vktZPX


Overview:

An application of Flask that:

- Allows users to search by keywords and filter by department in this list of apparel goods.

- Displays item details along with every review (both recently filed and dataset).

- Permits the submission of a new review by a client (title, text, category, etc.).

- Determines if the review is Recommended (1) or Not Recommended (0) using a trained text classification model (TF-IDF + Logistic Regression).

- Enables the client to override the model's recommendation.

2) How to Run Locally
 1) Create and activate a virtual environment
python -m venv venv
# macOS/Linux:
source venv/bin/activate
# Windows:
venv\Scripts\activate

 2) Install dependencies
pip install -r requirements.txt

 3) Start the app
python app.py

 4) Open in browser
http://127.0.0.1:5000/

3) Important Files:
app.py
assignment3_II.csv
tfidf_vectorizer.pkl
logisticregression_model.pkl
templates/
 -home.html
 - item.html
 - review.html
static/
 -style.css
 - review.css

4) Dependencies

Flask==2.3.3
pandas==2.1.4
joblib==1.3.2
scikit-learn==1.3.2
numpy==1.26.2
Jinja2==3.1.2

5) Video Demonstration (≤ 3.5 minutes)

The demo covers:
1) Clothes browsing: show tabs (pick a department), item grid, search count.
2) Creating a new review: fill form, show model prediction, optionally override, submit.
3) Displaying the new review: show it in the saved list and on the item’s details page.