import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from scipy.stats import rankdata
import warnings
warnings.filterwarnings('ignore')

class PredictionMerger:
    def __init__(self):
        self.scaler = MinMaxScaler()
        
    def load_predictions(self, class_file_path, rank_file_path):
        """Load classification and ranking prediction files"""
        self.class_df = pd.read_csv(class_file_path)
        self.rank_df = pd.read_csv(rank_file_path)
        
        print(f"Classification predictions: {len(self.class_df)} rows")
        print(f"Ranking predictions: {len(self.rank_df)} rows")
        
        return self.class_df, self.rank_df
    
    def preprocess_data(self):
        """Preprocess and align the datasets"""
        # Ensure consistent column names
        self.class_df.columns = ['id1', 'id2', 'id3', 'id5', 'pred']
        self.rank_df.columns = ['id1', 'id2', 'id3', 'id5', 'pred']
        
        # Convert date columns if needed
        self.class_df['id5'] = pd.to_datetime(self.class_df['id5'])
        self.rank_df['id5'] = pd.to_datetime(self.rank_df['id5'])
        
        # Find common records
        common_ids = set(self.class_df['id1']).intersection(set(self.rank_df['id1']))
        print(f"Common records between both approaches: {len(common_ids)}")
        
        # Merge datasets
        merged_df = pd.merge(
            self.class_df, 
            self.rank_df, 
            on=['id1', 'id2', 'id3', 'id5'], 
            how='outer',
            suffixes=('_class', '_rank')
        )
        
        # Fill missing values with median of respective columns
        merged_df['pred_class'] = merged_df['pred_class'].fillna(merged_df['pred_class'].median())
        merged_df['pred_rank'] = merged_df['pred_rank'].fillna(merged_df['pred_rank'].median())
        
        return merged_df
    
    def weighted_rank_aggregation(self, class_pred, rank_pred, customer_ids, weights):
        """Use Borda count-like weighted rank aggregation"""
        
        df = pd.DataFrame({
            'customer_id': customer_ids,
            'class_pred': class_pred,
            'rank_pred': rank_pred
        })
        
        # Get ranks (higher score = lower rank number)
        df['class_rank'] = df.groupby('customer_id')['class_pred'].rank(ascending=False)
        df['rank_rank'] = df.groupby('customer_id')['rank_pred'].rank(ascending=False)
        
        # Weighted Borda count
        max_rank = df.groupby('customer_id')['class_rank'].transform('max')
        df['class_borda'] = max_rank - df['class_rank'] + 1
        df['rank_borda'] = max_rank - df['rank_rank'] + 1
        
        # Combine Borda scores
        df['combined_score'] = (weights['classification'] * df['class_borda'] + 
                               weights['ranking'] * df['rank_borda'])
        
        # Normalize to [0, 1] range
        df['combined_score'] = self.scaler.fit_transform(df[['combined_score']])
        
        return df['combined_score'].values
    
    def weighted_average_merge(self, class_pred, rank_pred, weights):
        """Simple weighted average of normalized predictions"""
        # Normalize both predictions to [0, 1] range
        class_norm = self.scaler.fit_transform(class_pred.reshape(-1, 1)).flatten()
        rank_norm = self.scaler.fit_transform(rank_pred.reshape(-1, 1)).flatten()
        
        # Weighted average
        combined = (weights['classification'] * class_norm + 
                   weights['ranking'] * rank_norm)
        
        return combined
    
    def geometric_mean_merge(self, class_pred, rank_pred, weights):
        """Geometric mean of weighted predictions"""
        # Ensure positive values
        class_pred = np.clip(class_pred, 1e-8, 1.0)
        rank_pred = np.clip(rank_pred, 1e-8, 1.0)
        
        # Geometric mean
        combined = (class_pred ** weights['classification']) * (rank_pred ** weights['ranking'])
        
        return combined
    
    def rank_based_merge(self, class_pred, rank_pred, weights):
        """Convert predictions to ranks and then combine"""
        # Convert to ranks (higher prediction = lower rank)
        class_ranks = rankdata(-class_pred, method='dense')
        rank_ranks = rankdata(-rank_pred, method='dense')
        
        # Normalize ranks to [0, 1]
        class_ranks_norm = 1 - (class_ranks - 1) / (len(class_ranks) - 1)
        rank_ranks_norm = 1 - (rank_ranks - 1) / (len(rank_ranks) - 1)
        
        # Weighted combination
        combined = (weights['classification'] * class_ranks_norm + 
                   weights['ranking'] * rank_ranks_norm)
        
        return combined
    
    def ensemble_merge(self, class_pred, rank_pred, customer_ids, weights):
        """Ensemble of multiple merging strategies"""
        
        # Apply different merging strategies
        wa_result = self.weighted_average_merge(class_pred, rank_pred, weights)
        gm_result = self.geometric_mean_merge(class_pred, rank_pred, weights)
        rb_result = self.rank_based_merge(class_pred, rank_pred, weights)
        
        # For rank aggregation, we need to handle per-customer grouping
        if len(np.unique(customer_ids)) < len(customer_ids):
            wra_result = self.weighted_rank_aggregation(class_pred, rank_pred, customer_ids, weights)
        else:
            wra_result = wa_result  # Fallback if no customer grouping
        
        # Ensemble weights (can be tuned)
        ensemble_weights = {
            'weighted_avg': 0.3,
            'geometric_mean': 0.2,
            'rank_based': 0.2,
            'rank_aggregation': 0.3
        }
        
        # Combine all methods
        final_result = (ensemble_weights['weighted_avg'] * wa_result +
                       ensemble_weights['geometric_mean'] * gm_result +
                       ensemble_weights['rank_based'] * rb_result +
                       ensemble_weights['rank_aggregation'] * wra_result)
        
        # Ensure probabilities are in [0, 1] range
        final_result = np.clip(final_result, 0, 1)
        
        return final_result
    
    def merge_predictions(self, method='ensemble', weights=None):
        """Main function to merge predictions"""
        
        if weights is None:
            weights = {'classification': 0.6, 'ranking': 0.4}
        
        # Preprocess data
        merged_df = self.preprocess_data()
        
        class_pred = merged_df['pred_class'].values
        rank_pred = merged_df['pred_rank'].values
        customer_ids = merged_df['id2'].values
        
        # Choose merging method
        if method == 'weighted_average':
            combined_pred = self.weighted_average_merge(class_pred, rank_pred, weights)
        elif method == 'geometric_mean':
            combined_pred = self.geometric_mean_merge(class_pred, rank_pred, weights)
        elif method == 'rank_based':
            combined_pred = self.rank_based_merge(class_pred, rank_pred, weights)
        elif method == 'rank_aggregation':
            combined_pred = self.weighted_rank_aggregation(class_pred, rank_pred, customer_ids, weights)
        elif method == 'ensemble':
            combined_pred = self.ensemble_merge(class_pred, rank_pred, customer_ids, weights)
        else:
            raise ValueError(f"Unknown method: {method}")
        
        # Create final dataframe
        result_df = merged_df.copy()
        result_df['pred'] = combined_pred
        result_df = result_df[['id1', 'id2', 'id3', 'id5', 'pred']]
        
        return result_df
    
    def save_results(self, result_df, output_path):
        """Save merged predictions to file"""
        result_df.to_csv(output_path, index=False)
        print(f"Merged predictions saved to: {output_path}")
        
        # Print statistics
        print(f"\nPrediction Statistics:")
        print(f"Mean: {result_df['pred'].mean():.4f}")
        print(f"Std: {result_df['pred'].std():.4f}")
        print(f"Min: {result_df['pred'].min():.4f}")
        print(f"Max: {result_df['pred'].max():.4f}")
        print(f"25th percentile: {result_df['pred'].quantile(0.25):.4f}")
        print(f"50th percentile: {result_df['pred'].quantile(0.5):.4f}")
        print(f"75th percentile: {result_df['pred'].quantile(0.75):.4f}")

# Example usage
def main():
    # Initialize merger
    merger = PredictionMerger()
    
    # Load predictions
    class_file = 'submission_enhanced_v1_20250704_223514.csv'
    rank_file = 'submission_ranking_optimized_20250704_233131.csv'
    
    try:
        merger.load_predictions(class_file, rank_file)
        
        # Define weights (adjust based on your model performance)
        weights = {'classification': 0.7, 'ranking': 0.3}
        
        # Try different merging methods
        methods = ['weighted_average', 'geometric_mean', 'rank_based', 'rank_aggregation', 'ensemble']
        
        for method in methods:
            print(f"\n--- Using {method} method ---")
            result_df = merger.merge_predictions(method=method, weights=weights)
            
            # Save results
            output_file = f'merged_predictions_{method}.csv'
            merger.save_results(result_df, output_file)
            
    except FileNotFoundError:
        print("Please ensure both classification and ranking CSV files are in the current directory")
        print("Expected files: 'classification_predictions.csv' and 'ranking_predictions.csv'")

if __name__ == "__main__":
    main()