"""
Module 6 Week A — Integration: Entity Analysis Pipeline

Build a corpus-level entity analysis pipeline that preprocesses
climate articles (with language-aware handling), extracts entities,
computes statistics, and produces visualizations.

Run: python entity_analysis.py
"""

import unicodedata
from itertools import combinations
from collections import Counter

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import spacy


def load_corpus(filepath="data/climate_articles.csv"):
    """Load the climate articles dataset.

    Args:
        filepath: Path to the CSV file.

    Returns:
        DataFrame with columns: id, text, source, language, category.
    """
    # TODO: Load the CSV and return the DataFrame unchanged
    df = pd.read_csv(filepath)
    return df


def preprocess_corpus(df):
    """Add a language-aware `processed_text` column to the corpus.

    For every row, apply Unicode NFC normalization to `text` so that
    visually identical characters (composed vs. decomposed diacritics)
    compare equal downstream. The processed form preserves
     capitalization and punctuation — those are signals NER depends on.

    For Arabic rows (`language == 'ar'`), do not attempt English NLP
    processing: either pass the NFC-normalized text through unchanged
    or store an empty string. Either choice must not crash the
    pipeline.

    Args:
        df: DataFrame returned by load_corpus.

    Returns:
        Copy of df with a new `processed_text` column. The original
        `text` column is left intact so NER can still consume it.
    """
    # TODO: Copy df, apply unicodedata.normalize('NFC', t) to each
    #       text, branch on language for English vs. Arabic handling,
    #       write results into a new `processed_text` column
    df_processed = df.copy()
    
    def normalize_text(text):
        if isinstance(text, str):
            return unicodedata.normalize('NFC', text)
        return ""

    df_processed['processed_text'] = ""
    
    # Apply normalization to all rows first
    df_processed['processed_text'] = df_processed['text'].apply(normalize_text)
    
    # Clear processed_text for non-English rows
    df_processed.loc[df_processed['language'] != 'en', 'processed_text'] = ""
    
    return df_processed


def run_ner_pipeline(df, nlp):
    """Run spaCy NER on the English rows of a preprocessed corpus.

    Args:
        df: DataFrame with columns id, text, language, processed_text.
        nlp: A loaded spaCy Language object (e.g., en_core_web_sm).

    Returns:
        DataFrame with columns: text_id, entity_text, entity_label,
        start_char, end_char.
    """
    # TODO: Filter df to language == 'en', process each text with nlp,
    #       collect entities into rows, return as a DataFrame
    en_df = df[df['language'] == 'en'].copy()
    entities = []
    
    # Use nlp.pipe for efficient batch processing
    texts_and_ids = zip(en_df['processed_text'], en_df['id'])
    
    for doc, text_id in nlp.pipe(texts_and_ids, as_tuples=True):
        for ent in doc.ents:
            entities.append({
                'text_id': text_id,
                'entity_text': ent.text,
                'entity_label': ent.label_,
                'start_char': ent.start_char,
                'end_char': ent.end_char
            })
            
    return pd.DataFrame(entities)


def aggregate_entity_stats(entity_df, articles_df):
    """Compute frequency, co-occurrence, and per-category statistics.

    Args:
        entity_df: DataFrame with columns text_id, entity_text,
                   entity_label.
        articles_df: The source corpus DataFrame (with columns id,
                     category, ...). Used to join category onto
                     each entity for per-category aggregation.

    Returns:
        Dictionary with keys:
          'top_entities': DataFrame of top 20 entities by frequency
                          (columns: entity_text, entity_label, count)
          'label_counts': dict of entity_label -> total count
          'co_occurrence': DataFrame of entity pairs appearing in the
                           same text (columns: entity_a, entity_b,
                           co_count). Cap at top 50 pairs by co_count
                           (or filter to co_count >= 2) so the result
                           stays readable on the full corpus.
          'per_category': DataFrame of entity-label counts broken out
                          by article category (columns: category,
                          entity_label, count)
    """
    # TODO: Count entity frequencies (top 20), compute label totals,
    #       build co-occurrence pairs, and join on articles_df.id to
    #       compute per-category entity-label counts
    
    # 1. Top Entities
    top_entities = entity_df.groupby(['entity_text', 'entity_label']).size().reset_index(name='count')
    top_entities = top_entities.sort_values(by='count', ascending=False).head(20)
    
    # 2. Label Counts
    label_counts = entity_df.groupby('entity_label').size().to_dict()
    
    # 3. Co-occurrence
    co_occurrences = []
    for _, group in entity_df.groupby('text_id'):
        unique_ents = sorted(group['entity_text'].unique())
        if len(unique_ents) > 1:
            co_occurrences.extend(combinations(unique_ents, 2))
            
    pair_counts = Counter(co_occurrences)
    co_occurrence_df = pd.DataFrame([
        {'entity_a': pair[0], 'entity_b': pair[1], 'co_count': count}
        for pair, count in pair_counts.items()
    ])
    co_occurrence_df = co_occurrence_df[co_occurrence_df['co_count'] >= 2].sort_values('co_count', ascending=False).head(50)
    
    # 4. Per-category
    merged = entity_df.merge(articles_df[['id', 'category']], left_on='text_id', right_on='id')
    per_category = merged.groupby(['category', 'entity_label']).size().reset_index(name='count')
    
    return {
        'top_entities': top_entities,
        'label_counts': label_counts,
        'co_occurrence': co_occurrence_df,
        'per_category': per_category
    }


def visualize_entity_distribution(stats, output_path="entity_distribution.png"):
    """Create a bar chart of the top 20 entities by frequency.

    Args:
        stats: Dictionary from aggregate_entity_stats (must contain
               'top_entities' DataFrame).
        output_path: File path to save the chart.
    """
    # TODO: Create a horizontal bar chart of top entities, colored or
    #       grouped by entity type, save to output_path
    df = stats['top_entities']
    
    plt.figure(figsize=(10, 8))
    plt.barh(df['entity_text'], df['count'], color='skyblue')
    plt.xlabel('Frequency')
    plt.ylabel('Entity')
    plt.title('Top 20 Entities by Frequency')
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def generate_report(stats, co_occurrence):
    """Generate a text summary of entity analysis findings.

    Args:
        stats: Dictionary from aggregate_entity_stats.
        co_occurrence: Co-occurrence DataFrame from stats.

    Returns:
        String containing a structured report with: entity counts
        per type, top 5 most frequent entities, top 3 co-occurring
        pairs, and a brief summary.
    """
    # TODO: Build a formatted report string from the statistics
    top_5 = stats['top_entities'].head(5)
    
    report = "Entity Analysis Report\n"
    report += "======================\n\n"
    
    report += "Label Counts:\n"
    for label, count in stats['label_counts'].items():
        report += f"- {label}: {count}\n"
        
    report += "\nTop 5 Most Frequent Entities:\n"
    for _, row in top_5.iterrows():
        report += f"- {row['entity_text']} ({row['entity_label']}): {row['count']}\n"
        
    report += "\nTop 3 Co-occurring Entity Pairs:\n"
    if not co_occurrence.empty:
        for i, row in co_occurrence.head(3).iterrows():
            report += f"- {row['entity_a']} & {row['entity_b']}: {row['co_count']} occurrences\n"
    else:
        report += "- No significant co-occurrences found.\n"
        
    report += "\nSummary:\n"
    report += "This pipeline automates climate article analysis by standardizing text and using SpaCy for Named Entity Recognition. It calculates key entity statistics and relationships across categories, ultimately delivering insights through structured reports and visual charts.."
    
    return report


if __name__ == "__main__":
    nlp = spacy.load("en_core_web_sm")

    # Load and preprocess the corpus
    raw = load_corpus()
    if raw is not None:
        corpus = preprocess_corpus(raw)
        if corpus is not None:
            print(f"Corpus: {len(corpus)} articles")
            print(f"Languages: {corpus['language'].value_counts().to_dict()}")
            print(f"Categories: {corpus['category'].value_counts().to_dict()}")

            # Run NER on English rows
            entities = run_ner_pipeline(corpus, nlp)
            if entities is not None:
                print(f"\nExtracted {len(entities)} entities")

                # Aggregate statistics
                stats = aggregate_entity_stats(entities, corpus)
                if stats is not None:
                    print(f"\nLabel counts: {stats['label_counts']}")
                    print(f"\nTop 5 entities:")
                    print(stats["top_entities"].head())
                    print(f"\nPer-category counts (head):")
                    print(stats["per_category"].head())

                    # Visualize
                    visualize_entity_distribution(stats)
                    print("\nVisualization saved to entity_distribution.png")

                    # Generate report
                    report = generate_report(stats, stats.get("co_occurrence"))
                    if report is not None:
                        print(f"\n{'='*50}")
                        print(report)