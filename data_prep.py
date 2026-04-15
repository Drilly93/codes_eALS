import os
import sys

os.environ['PYSPARK_PYTHON'] = sys.executable
os.environ['PYSPARK_DRIVER_PYTHON'] = sys.executable


from pyspark.sql import DataFrame
import pyspark.sql.functions as F
from pyspark.ml.feature import StringIndexer, StringIndexerModel
from typing import Tuple, Dict

class ImplicitDataPreprocessor:
    """
    Classe dédiée à la préparation, au filtrage et à l'indexation des données 
    pour les algorithmes de recommandation implicite distribués.
    """

    def __init__(self, user_col: str = "user_id", item_col: str = "business_id"):
        self.user_col = user_col
        self.item_col = item_col
        self.indexer_models: Dict[str, StringIndexerModel] = {}

    def _filter_interactions(self, df: DataFrame, min_interactions: int) -> DataFrame:
        df.cache()
        current_count = df.count()
        previous_count = -1
        iteration = 1

        while current_count != previous_count:
            previous_count = current_count

            # Filtrage utilisateurs
            user_counts = df.groupBy(self.user_col).agg(F.count("*").alias("u_count"))
            valid_users = user_counts.filter(F.col("u_count") >= min_interactions).select(self.user_col)
            df = df.join(valid_users, on=self.user_col, how="inner")

            # Filtrage items
            item_counts = df.groupBy(self.item_col).agg(F.count("*").alias("i_count"))
            valid_items = item_counts.filter(F.col("i_count") >= min_interactions).select(self.item_col)
            df = df.join(valid_items, on=self.item_col, how="inner")
            df = df.localCheckpoint() 
            
            current_count = df.count()
            print(f"Itération {iteration}: {current_count} interactions restantes.")
            iteration += 1

        return df

    def _create_integer_indices(self, df: DataFrame) -> DataFrame:
        user_indexer = StringIndexer(inputCol=self.user_col, outputCol="user_idx")
        user_model = user_indexer.fit(df)
        df = user_model.transform(df)
        
        item_indexer = StringIndexer(inputCol=self.item_col, outputCol="item_idx")
        item_model = item_indexer.fit(df)
        df = item_model.transform(df)

        self.indexer_models['user'] = user_model
        self.indexer_models['item'] = item_model

        df = df.withColumn("user_idx", F.col("user_idx").cast("integer")) \
               .withColumn("item_idx", F.col("item_idx").cast("integer"))

        return df

    def _compute_item_popularity(self, df: DataFrame) -> DataFrame:
        total_interactions = df.count()
        
        item_counts = df.groupBy("item_idx").agg(F.count("*").alias("count"))
        df_popularity = item_counts.withColumn("f_i", F.col("count") / F.lit(total_interactions))
        
        df_popularity = df_popularity.select("item_idx", "f_i").cache()
        df_popularity.count() 
        
        return df_popularity

    def transform(self, df_raw: DataFrame, min_interactions: int = 10) -> Tuple[DataFrame, DataFrame]:
        df_base = df_raw.select(self.user_col, self.item_col)
        df_filtered = self._filter_interactions(df_base, min_interactions)
        df_indexed = self._create_integer_indices(df_filtered)
        df_popularity = self._compute_item_popularity(df_indexed)

        df_final = df_indexed.withColumn("rating", F.lit(1.0).cast("float")) \
                             .select("user_idx", "item_idx", "rating")
        
        df_final = df_final.repartition("user_idx").cache()
        df_final.count() 

        print("--- Pipeline de données terminée avec succès ! ---")
        return df_final, df_popularity
