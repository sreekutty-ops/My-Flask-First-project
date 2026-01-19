# Importing essential libraries
from flask import Flask, render_template, request   # web app, html templates, handling form/query
import pandas as pd                                # data wrangling (CSV and dataframe)
import joblib                                    # load saved ML model + vectorizer
import os, csv                                     # file system checks
import datetime as dt                              # timestamp for reviews
import uuid                                        # generate unique IDs for each user review

# i created a single place where user-submitted reviews
USER_REVIEWS_FILE = "user_reviews.csv"
# my reviews CSV must have the standard set of columns (order matters).
REVIEW_COLS = [
    "Review ID",
    "Clothing ID", "Title", "Review Text", "Rating",
    "Recommended IND", "Department Name", "Class Name",
    "Clothes Title", "Clothes Description", "created_at"
]

def _empty_reviews_df():
    # provide a reviews table with the appropriate columns that is entirely empty.
    return pd.DataFrame(columns=REVIEW_COLS)

def load_user_reviews_safely(path: str) -> pd.DataFrame:
    # Make a new file and load it if the old one has 0 bytes or is missing.
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        _empty_reviews_df().to_csv(path, index=False)
        return _empty_reviews_df()

    # Start with a standard read (fast path).
    try:
        df = pd.read_csv(path)
    except Exception:
        # Read again, omitting garbage rows, and then sanitise columns if parsing blows.
        df = pd.read_csv(path, on_bad_lines="skip", engine="python")
        # Keep only known columns, add missing, keep order
        ## Verify that all required columns are present; add blanks as necessary.
        for c in REVIEW_COLS:
            if c not in df.columns:
                df[c] = ""
        # Only reorder according to our schema.
        df = df[REVIEW_COLS]
        # Replace the file with a normalised, clean copy.
        df.to_csv(path, index=False)  
    else:
        # Ensure exact schema/order
        for c in REVIEW_COLS:
            if c not in df.columns:
                df[c] = ""
        df = df[REVIEW_COLS]
    return df
# Append one review with proper quoting so commas/newlines in text don't corrupt the CSV.
def append_user_review(path: str, row_dict: dict):
    # Put what we got into known columns (removing extras, filling in blanks).
    row = {c: row_dict.get(c, "") for c in REVIEW_COLS}
    file_exists = os.path.exists(path) and os.path.getsize(path) > 0
    # Use csv writer with quoting to avoid future corruption
    with open(path, "a", newline="", encoding="utf-8") as f:
        # To maintain the CSV neat even with jumbled text, use DictWriter with full quoting.
        writer = csv.DictWriter(f, fieldnames=REVIEW_COLS,
                                quoting=csv.QUOTE_ALL, 
                                escapechar="\\")
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)

# Make or fix a reviews file, then store it in memory for easy access.
user_reviews_df = load_user_reviews_safely(USER_REVIEWS_FILE)

# our web app container
app = Flask(__name__)
# tiny helper 
def identity(x): return x



#  Load our clothing dataset
df = pd.read_csv("assignment3_II.csv")

# loading the pretrained text vectorizer + classifier for recommendation prediction
tfidf = joblib.load("tfidf_vectorizer.pkl")   # fitted vectorizer
model = joblib.load("logisticregression_model.pkl")       # fitted classifier

# collapse to unique products so the home page doesn't show duplicates
unique_df = df[
    ['Clothing ID', 'Title', 'Clothes Title', 'Clothes Description', 'Class Name', 'Department Name']
]

# build a neat, stable list of department tabs for the UI
CATEGORIES = sorted(df['Department Name'].dropna().unique().tolist())
# Use the FULL dataset for listing/search (includes duplicates)
ITEMS_SOURCE = df

# Now, I developed the routes

# home page for showing products, category, tabs, search
@app.route('/')
def home():
    query = (request.args.get('q') or '').strip()
    category = (request.args.get('category') or '').strip()

    # no duplicates shows all rows
    items_df = ITEMS_SOURCE.copy()

    # filter by department
    if category:
        items_df = items_df[
            items_df['Department Name'].fillna('').str.lower() == category.lower()
        ]

    # keyword search
    if query:
        base = query.lower().strip()
        forms = {base}
        if base.endswith('es'):
            forms.add(base[:-2])
        elif base.endswith('s'):
            forms.add(base[:-1])
            forms.add(base)
        else:
            forms.add(base + 's')
            forms.add(base + 'es')

        s_title   = items_df['Title'].fillna('').str.lower()
        s_name    = items_df['Clothes Title'].fillna('').str.lower()
        s_desc    = items_df['Clothes Description'].fillna('').str.lower()
        s_class   = items_df['Class Name'].fillna('').str.lower()
        s_dept    = items_df['Department Name'].fillna('').str.lower()

        mask = False
        for f in forms:
            m = (
                s_title.str.contains(f, regex=False) |
                s_name.str.contains(f, regex=False)  |
                s_desc.str.contains(f, regex=False)  |
                s_class.str.contains(f, regex=False) |
                s_dept.str.contains(f, regex=False)
            )
            mask = (mask | m) if isinstance(mask, pd.Series) else m
        items_df = items_df[mask]

    # Convert the template to dicts (including duplicates)
    items = items_df.to_dict(orient='records')

    # Recent reviews panel
    recent_reviews = []
    if category:
        base_reviews = df[df['Department Name'].fillna('').str.lower() == category.lower()]
        base_cols = ['Clothing ID','Title','Clothes Title','Review Text','Recommended IND','created_at']
        if 'created_at' not in base_reviews.columns:
            base_reviews = base_reviews.assign(created_at='')
        base_reviews = base_reviews[base_cols]

        user_rev = user_reviews_df[user_reviews_df['Department Name'].fillna('').str.lower() == category.lower()]
        if 'created_at' not in user_rev.columns:
            user_rev = user_rev.assign(created_at='')
        user_rev = user_rev[base_cols]

        merged = pd.concat([base_reviews, user_rev], ignore_index=True)
        merged['__ts'] = pd.to_datetime(merged['created_at'], errors='coerce')
        merged = merged.sort_values('__ts', ascending=False).drop(columns='__ts')
        recent_reviews = merged.head(8).fillna('').to_dict(orient='records')
    # render the home page
    return render_template(
        'home.html',
        items=items,
        query=query,
        count=len(items),              
        categories=CATEGORIES,
        active_category=category,
        recent_reviews=recent_reviews
    )


# product detail page which shoes info and all reviews for that item
@app.route('/item/<int:clothing_id>')
def item_detail(clothing_id):
    # Find the product rows (there may be more than one row because of the numerous evaluations).
    item_rows = df[df['Clothing ID'] == clothing_id]
    if item_rows.empty:
        return "Item not found", 404
    product = item_rows.iloc[0].to_dict()# Any row contains the necessary product fields.

    # base reviews that ship with the dataset
    review_cols = ['Title', 'Review Text', 'Rating', 'Recommended IND']
    reviews = item_rows[review_cols].fillna("").to_dict(orient='records')

    # add any user-submitted reviews for the same product id.
    u = user_reviews_df[user_reviews_df['Clothing ID'].astype(str) == str(clothing_id)]
    if not u.empty:
        reviews.extend(u[review_cols].fillna("").to_dict(orient='records'))

    #show newest first if timestamp exist
    reviews = sorted(reviews, key=lambda x: x.get("created_at", ""), reverse=True)

    return render_template('item.html', product=product, reviews=reviews)



# review form page
@app.route('/review', methods=['GET', 'POST'])
def review():
    global user_reviews_df # we keep an in-memory cache in sync with the CSV
    prediction = None
    success = None
    error = None

    if request.method == 'POST':
        try:
            # 1) pull form fields
            review_text = (request.form.get('review') or '').strip()
            clothing_id = (request.form.get('clothing_id') or '').strip()
            title = (request.form.get('title') or '').strip()
            category = (request.form.get('category') or '').strip()
            description = (request.form.get('description') or '').strip()
            name = (request.form.get('name') or '').strip()
            rating = (request.form.get('rating') or '').strip()

            # 2) Find out if the model thinks this is a suggested item.
            X_new = tfidf.transform([review_text])
            model_pred = int(model.predict(X_new)[0])
            prediction = "✅ Recommended" if model_pred == 1 else "❌ Not Recommended"

            # 3) If the user wishes, allow them to override the model, if not, maintain the model's selection.
            user_choice = int(request.form.get('user_recommend', str(model_pred)))

            #4) create a row with a distinct review ID
            review_id = str(uuid.uuid4())
            new_review = {
                "Review ID": review_id,
                "Clothing ID": clothing_id,
                "Title": title,
                "Review Text": review_text,
                "Rating": rating,
                "Recommended IND": user_choice,   
                "Department Name": category,
                "Class Name": "",
                "Clothes Title": name,
                "Clothes Description": description,
                "created_at": dt.datetime.utcnow().isoformat()
            }

            # 5) safely save to CSV format 
            append_user_review(USER_REVIEWS_FILE, new_review)
            user_reviews_df = pd.concat([user_reviews_df, pd.DataFrame([new_review])], ignore_index=True)

            success = "🎉 Your review has been saved."

        except Exception as e:
            error = f"❌ Error saving review: {e}"
    # always show the accumulated saved reviews on the page
    saved_reviews = user_reviews_df.to_dict(orient='records')

    return render_template(
        'review.html',
        prediction=prediction,   # show model’s suggestion
        success=success,         # green success banner after save
        error=error,             # red error banner if anything breaks
        saved_reviews=saved_reviews
    )
