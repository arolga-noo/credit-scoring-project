import sys
import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

def main(input_path, output_dir):
    print(f"Загрузка данных из {input_path}...")
    df = pd.read_csv(input_path)
    
    if 'ID' in df.columns:
        df = df.drop('ID', axis=1)
        
    df = df.rename(columns={'default.payment.next.month': 'default'})
    
    print("Генерация новых признаков...")
    df['AGE_BIN'] = pd.cut(df['AGE'], bins=[0, 25, 35, 45, 55, 100], labels=[1, 2, 3, 4, 5]).astype(int)
    df['AVG_PAY_AMT'] = df[['PAY_AMT1', 'PAY_AMT2', 'PAY_AMT3']].mean(axis=1)
    df['PAY_TO_BILL_RATIO'] = df['PAY_AMT1'] / (df['BILL_AMT1'] + 1)
    df['PAY_TO_BILL_RATIO'] = df['PAY_TO_BILL_RATIO'].replace([np.inf, -np.inf], 0)
    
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