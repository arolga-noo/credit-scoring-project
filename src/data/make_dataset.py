import sys
import os
import pandas as pd
from sklearn.model_selection import train_test_split
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.features.build_features import build_features

def main(input_path, output_dir):
    print(f"Загрузка данных из {input_path}...")
    df = pd.read_csv(input_path)
    
    if 'ID' in df.columns:
        df = df.drop('ID', axis=1)
        
    df = df.rename(columns={'default.payment.next.month': 'default'})
    
    # Вызываем наш новый модуль фичей
    df = build_features(df)
    
    print("Разделение на train и test...")
    train_df, test_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df['default'])
    
    os.makedirs(output_dir, exist_ok=True)
    train_df.to_csv(os.path.join(output_dir, 'train.csv'), index=False)
    test_df.to_csv(os.path.join(output_dir, 'test.csv'), index=False)
    print("Готово! Данные сохранены в", output_dir)

if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Использование: python make_dataset.py <input_path> <output_dir>")
        sys.exit(1)
    main(sys.argv[1], sys.argv[2])