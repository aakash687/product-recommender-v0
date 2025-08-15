import streamlit as st
import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer, util

# --- Caching Functions for Performance ---
@st.cache_data
def load_data(filepath="dataset.csv"):
    """Loads the main dataset."""
    return pd.read_csv(filepath)

@st.cache_data
def load_product_data(filepath="product_df.csv"):
    """Loads the product data."""
    return pd.read_csv(filepath)

@st.cache_resource
def load_sentence_transformer():
    """Loads the Sentence Transformer model."""
    return SentenceTransformer('all-MiniLM-L6-v2')

@st.cache_data
def load_product_embeddings(filepath="product_embeddings.npy"):
    """Loads the product embeddings."""
    return np.load(filepath)

# --- Recommendation & Search Functions ---
def search_products(df, query):
    """Searches for products based on a query."""
    if not query:
        return df
    return df[df['product_name'].str.contains(query, case=False) | 
              df['category'].str.contains(query, case=False) | 
              df['tags'].str.contains(query, case=False)]

def find_semantically_similar_products(query, product_df, sentence_model, product_embeddings, top_n=4):
    """Finds top_n similar products based on semantic similarity to a query."""
    if not query:
        return pd.DataFrame()
    query_embedding = sentence_model.encode(query, convert_to_tensor=True)
    cosine_scores = util.pytorch_cos_sim(query_embedding, product_embeddings)[0]
    
    # Get all results sorted descending
    all_results_indices = np.argsort(-cosine_scores.numpy())
    
    # Filter out the query product itself if it's in the results
    # Find the index of the query product in product_df
    query_product_idx = -1
    if query in product_df['product_name'].values:
        query_product_idx = product_df[product_df['product_name'] == query].index[0]

    filtered_results_indices = []
    for idx in all_results_indices:
        if idx != query_product_idx: # Exclude the query product itself
            filtered_results_indices.append(idx)
        if len(filtered_results_indices) >= top_n: # Stop once we have enough
            break
            
    # Select products and scores based on filtered indices
    similar_products = product_df.iloc[filtered_results_indices].copy()
    similar_products['match_score'] = cosine_scores.numpy()[filtered_results_indices]
    
    return similar_products

def get_trending_products(df, top_n=8):
    """Returns the top_n most rated products."""
    trending = df.sort_values(by='rating', ascending=False).head(top_n)
    return trending

def get_new_arrivals(df, top_n=8):
    """Returns the top_n products (simulated as new arrivals)."""
    # For a real app, this would be based on a 'date_added' column
    return df.sample(n=top_n, random_state=42) # Random sample for simulation

def get_inspired_by_history(df, top_n=8):
    """Simulates 'inspired by your browsing history' by picking a random category."""
    if not df.empty:
        random_category = df['category'].sample(1).iloc[0]
        return df[df['category'] == random_category].sample(n=min(top_n, len(df[df['category'] == random_category])), random_state=42)
    return pd.DataFrame()

# --- UI Functions ---
def display_product_card(product, page_type="search", carousel_title=""):
    """Displays a single product in a card."""
    st.image(product['image_url'], width=150)
    st.subheader(product['product_name'])
    st.write(f"**Category:** {product['category']}")
    st.write(f"**Rating:** {product['rating']} / 5.0")
    if 'match_score' in product:
        st.write(f"**Match Score:** {product['match_score']:.2f}")
    
    if page_type == "search":
        if st.button("View Details", key=f"view_{product['product_id']}"):
            st.session_state.page = "product_detail"
            st.session_state.selected_product_name = product['product_name']
            st.rerun()
    elif page_type == "recommendation":
        # For recommendation carousels, clicking should also go to detail page
        if st.button("View Details", key=f"rec_view_{carousel_title}_{product['product_id']}"):
            st.session_state.page = "product_detail"
            st.session_state.selected_product_name = product['product_name']
            st.rerun()


def display_product_carousel(title, products_df):
    """Displays a horizontal carousel of products."""
    st.header(title)
    if not products_df.empty:
        num_products = len(products_df)
        num_cols = min(num_products, 5) # Display up to 5 products per row
        cols = st.columns(num_cols)
        for i, (_, product) in enumerate(products_df.iterrows()):
            with cols[i % num_cols]:
                display_product_card(product, page_type="recommendation", carousel_title=title)
    else:
        st.write("No products available.")

# --- Page Navigation ---
def go_home():
    st.session_state.page = "home"
    st.session_state.search_query = ""
    st.session_state.selected_product_name = None
    st.rerun()

def go_to_search_results(query):
    st.session_state.page = "search_results"
    st.session_state.search_query = query
    st.session_state.selected_product_name = None
    st.rerun()

# --- Streamlit App UI ---
st.set_page_config(page_title="AI E-commerce Recommender", layout="wide")

# Load data and models (only once)
df = load_data()
product_df = load_product_data()
sentence_model = load_sentence_transformer()
product_embeddings = load_product_embeddings()

# Initialize session state for page management
if 'page' not in st.session_state:
    st.session_state.page = "home"
if 'search_query' not in st.session_state:
    st.session_state.search_query = ""
if 'selected_product_name' not in st.session_state:
    st.session_state.selected_product_name = None

# --- Header and Search Bar (always visible) ---
st.title("🛍️ AI E-commerce Recommender")
search_query_input = st.text_input("Search for products or categories:", st.session_state.search_query, key="main_search_bar")
if search_query_input != st.session_state.search_query:
    go_to_search_results(search_query_input)

# --- Page Rendering ---
if st.session_state.page == "home":
    st.header("Welcome to our Store!")
    
    # Display recommendation carousels
    display_product_carousel("🔥 Trending Now", get_trending_products(product_df))
    display_product_carousel("✨ New Arrivals", get_new_arrivals(product_df))
    display_product_carousel("💡 Inspired by Your Browsing History", get_inspired_by_history(product_df))

elif st.session_state.page == "search_results":
    st.header(f"Search Results for '{st.session_state.search_query}'")
    search_results = search_products(product_df, st.session_state.search_query)
    
    if not search_results.empty:
        num_cols = 4
        cols = st.columns(num_cols)
        for i, (_, row) in enumerate(search_results.iterrows()):
            with cols[i % num_cols]:
                display_product_card(row, page_type="search")
    else:
        st.write("No products found matching your search.")

    st.write("---_---")
    st.header("Similar Products (AI Recommendation)")
    similar_prods = find_semantically_similar_products(st.session_state.search_query, product_df, sentence_model, product_embeddings)
    if not similar_prods.empty:
        num_cols = 4
        cols = st.columns(num_cols)
        for i, (_, row) in enumerate(similar_prods.iterrows()):
            with cols[i % num_cols]:
                display_product_card(row, page_type="recommendation")
    else:
        st.write("No similar products found based on your query.")

elif st.session_state.page == "product_detail":
    if st.session_state.selected_product_name:
        selected_product_details = df[df['product_name'] == st.session_state.selected_product_name].iloc[0]
        
        st.header(selected_product_details['product_name'])

        col1, col2 = st.columns([1, 2]) # Adjust column width for image and details
        with col1:
            st.image(selected_product_details['image_url'], use_container_width=True)
        with col2:
            st.write(f"**Category:** {selected_product_details['category']}")
            st.write(f"**Rating:** {selected_product_details['rating']} / 5.0")
            st.write(f"**Description:** {selected_product_details['description']}")

            st.subheader("Specifications")
            specs_str = selected_product_details.get('specifications', '')
            if specs_str and isinstance(specs_str, str):
                specs = [s.strip().split(':') for s in specs_str.split(';')]
                for spec in specs:
                    if len(spec) == 2:
                        st.write(f"**{spec[0].strip()}:** {spec[1].strip()}")
            else:
                st.write("No specifications available.")
        
        st.write("---_---")
        st.subheader("Customer Reviews")
        reviews_str = selected_product_details.get('reviews', '')
        if reviews_str:
            reviews = [r.strip() for r in reviews_str.split(';')]
            for review in reviews:
                st.write(f"- {review}")
        else:
            st.write("No reviews available.")

        st.write("---_---")
        st.subheader("Questions & Answers")
        qa_str = selected_product_details.get('questions_and_answers', '')
        if qa_str:
            qas = [qa.strip() for qa in qa_str.split(';')]
            for qa in qas:
                st.write(f"- {qa}")
        else:
            st.write("No questions or answers available.")

        st.write("---_---")
        st.header("More Recommendations")

        # Frequently Bought Together (simulated by finding products from the same category)
        st.subheader("Frequently Bought Together")
        related_prods = product_df[product_df['category'] == selected_product_details['category']].sample(n=min(4, len(product_df[product_df['category'] == selected_product_details['category']])), random_state=42)
        display_product_carousel("Frequently Bought Together", related_prods)

        # Customers Who Viewed This Item Also Viewed (semantic similarity to current product)
        st.subheader("Customers Who Viewed This Item Also Viewed")
        viewed_also_viewed_prods = find_semantically_similar_products(selected_product_details['product_name'], product_df, sentence_model, product_embeddings)
        display_product_carousel("Customers Who Viewed This Item Also Viewed", viewed_also_viewed_prods)

        if st.button("Back to Home"): # Changed from Back to search
            go_home()