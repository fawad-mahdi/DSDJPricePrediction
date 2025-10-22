"""Data preprocessing utilities for price prediction."""
import string
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

# Initialize stemmer
porter = PorterStemmer()

# Load stop words
try:
    stop = stopwords.words('english')
except LookupError:
    import nltk
    nltk.download('stopwords')
    stop = stopwords.words('english')


def fill_missing_values(data: pd.DataFrame) -> pd.DataFrame:
    """Fill missing values in the dataset.

    Args:
        data: Input DataFrame

    Returns:
        DataFrame with missing values filled
    """
    data = data.copy()
    data['category_name'].fillna(value='Other', inplace=True)
    data['brand_name'].fillna(value='unknown', inplace=True)
    data['item_description'].fillna(value='No description yet', inplace=True)
    data['name'].fillna(value='', inplace=True)
    return data


def remove_punctuation(sentence: str) -> str:
    """Remove punctuation from a sentence.

    Args:
        sentence: Input string

    Returns:
        String without punctuation
    """
    if not isinstance(sentence, str):
        return ""
    return sentence.translate(str.maketrans('', '', string.punctuation))


def remove_stop_words(text: str) -> str:
    """Remove stop words from text.

    Args:
        text: Input text

    Returns:
        Text without stop words
    """
    if not isinstance(text, str):
        return ""
    return ' '.join([word for word in text.lower().split() if word not in stop])


def to_lower(text: str) -> str:
    """Convert text to lowercase.

    Args:
        text: Input text

    Returns:
        Lowercase text
    """
    if not isinstance(text, str):
        return ""
    return text.lower()


def transform_category_name(category_name: str) -> tuple:
    """Split category name into main, sub1, and sub2.

    Args:
        category_name: Category string in format 'Main/Sub1/Sub2'

    Returns:
        Tuple of (main, sub1, sub2)
    """
    try:
        parts = category_name.split('/')
        if len(parts) >= 3:
            return parts[0], parts[1], parts[2]
        elif len(parts) == 2:
            return parts[0], parts[1], 'Other'
        elif len(parts) == 1:
            return parts[0], 'Other', 'Other'
        else:
            return 'Other', 'Other', 'Other'
    except Exception:
        return 'Other', 'Other', 'Other'


def preprocess_text(text: str) -> str:
    """Apply all text preprocessing steps.

    Args:
        text: Input text

    Returns:
        Preprocessed text
    """
    if not isinstance(text, str):
        return ""
    text = remove_punctuation(text)
    text = remove_stop_words(text)
    text = to_lower(text)
    return text


def preprocess_data(data: pd.DataFrame, is_training: bool = False) -> pd.DataFrame:
    """Preprocess the entire dataset.

    Args:
        data: Input DataFrame
        is_training: Whether this is training data (to remove zero prices)

    Returns:
        Preprocessed DataFrame
    """
    # Fill missing values
    data = fill_missing_values(data)

    # Remove items with zero price in training
    if is_training and 'price' in data.columns:
        data = data[data['price'] != 0].copy()

    # Convert to string
    data['item_description'] = data['item_description'].astype(str)
    data['name'] = data['name'].astype(str)

    # Create category features
    category_splits = data['category_name'].apply(transform_category_name)
    data['category_main'] = category_splits.apply(lambda x: x[0])
    data['category_sub1'] = category_splits.apply(lambda x: x[1])
    data['category_sub2'] = category_splits.apply(lambda x: x[2])

    # Preprocess text fields
    data['item_description'] = data['item_description'].apply(preprocess_text)
    data['name'] = data['name'].apply(preprocess_text)

    return data
