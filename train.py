import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Embedding, Flatten, Concatenate, Dense

def load_data(filepath="dataset.csv"):
    """Loads and preprocesses the dataset."""
    df = pd.read_csv(filepath)
    df['product_idx'] = df['product_id'].astype('category').cat.codes
    df['user_idx'] = df['user_id'].astype('category').cat.codes
    return df

def train_and_save_embeddings(df):
    """Trains the Sentence Transformer and saves the embeddings."""
    print("Training Sentence Transformer and generating embeddings...")
    model = SentenceTransformer('all-MiniLM-L6-v2')
    product_df = df.drop_duplicates(subset=['product_name']).reset_index(drop=True)
    descriptions = product_df['description'].tolist()
    embeddings = model.encode(descriptions, convert_to_tensor=True)
    np.save("product_embeddings.npy", embeddings.numpy())
    product_df.to_csv("product_df.csv", index=False)
    print("Embeddings and product data saved.")

def train_and_save_ncf_model(df):
    """Trains and saves the NCF model."""
    print("Training NCF model...")
    num_users = df['user_idx'].nunique()
    num_products = df['product_idx'].nunique()
    
    user_input = Input(shape=(1,), name='user_input')
    user_embedding = Embedding(num_users, 50, name='user_embedding')(user_input)
    user_vec = Flatten(name='flatten_user')(user_embedding)
    product_input = Input(shape=(1,), name='product_input')
    product_embedding = Embedding(num_products, 50, name='product_embedding')(product_input)
    product_vec = Flatten(name='flatten_product')(product_embedding)
    concat = Concatenate()([user_vec, product_vec])
    dense = Dense(128, activation='relu')(concat)
    dense = Dense(64, activation='relu')(dense)
    output = Dense(1, activation='linear')(dense)
    model = Model(inputs=[user_input, product_input], outputs=output)
    model.compile(optimizer='adam', loss='mean_squared_error')

    X = df[['user_idx', 'product_idx']].values
    y = df['rating'].values
    model.fit([X[:, 0], X[:, 1]], y, batch_size=32, epochs=20, verbose=1)
    
    model.save("ncf_model.keras")
    print("NCF model saved.")

if __name__ == "__main__":
    df = load_data()
    train_and_save_embeddings(df)
    train_and_save_ncf_model(df)
    print("Training complete.")
