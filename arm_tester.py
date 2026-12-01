#point the directory back to the parent
from pathlib import Path

from PAMI.frequentPattern.basic import FPGrowth as fpgrowth
from instacart_loader import CSR_Loader
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from mpl_toolkits.mplot3d import Axes3D

l = CSR_Loader()
data = l.load("hot_baskets_products")
n = data.shape[0]

result = []
minsup = round(n * .0001)
col_sums = data.sum(axis=0).A.flatten()
cols_to_keep = col_sums > minsup
original_indices = np.where(cols_to_keep)[0]


data_filtered = data[:, cols_to_keep]
transactions = [' '.join(str(original_indices[j]) for j in row.nonzero()[1]) 
                for row in data_filtered]

# Create DataFrame with "Transactions" column
data_df = pd.DataFrame({'Transactions': transactions})

print(f"DataFrame shape: {data_df.shape}")
print(f"Example transaction: {data_df['Transactions'].iloc[0]}")
print(f"Number of kept columns: {len(original_indices)}")

# Run FPGrowth to find frequent itemsets
obj = fpgrowth.FPGrowth(iFile=data_df, minSup=minsup, sep=' ')
obj.mine()
patterns = obj.getPatterns()

print(f"Found {len(patterns)} frequent itemsets")

# Generate association rules from patterns
# We need to manually calculate confidence and lift
from itertools import combinations

rules = []
n_transactions = data_filtered.shape[0]
confident = 0

for itemset, support in patterns.items():
    # itemset is already a tuple, not a string
    items = list(itemset) if isinstance(itemset, tuple) else [itemset]
    
    if len(items) > 1:
        # Generate rules for all possible splits
        for i in range(1, len(items)):
            for antecedent_items in combinations(items, i):
                antecedent = tuple(sorted(antecedent_items))
                consequent_items = tuple(item for item in items if item not in antecedent_items)
                consequent = tuple(sorted(consequent_items))
                
                # Calculate metrics
                if antecedent in patterns:
                    support_rule = support
                    confidence = support / patterns[antecedent]
                    if confidence > 0.5:
                        confident += 1
                    
                    # Calculate lift
                    if consequent in patterns:
                        support_consequent = patterns[consequent] / n_transactions
                        lift = confidence / support_consequent
                        
                        rules.append({
                            'antecedent': antecedent,
                            'consequent': consequent,
                            'support': support_rule,
                            'confidence': confidence,
                            'lift': lift,
                            'length': len(items)  # Total itemset length
                        })

print(f"Generated {len(rules)} association rules")
print(f"{confident} > conf .5")

# Extract metrics from FPGrowth rules
supports = [rule['support'] for rule in rules]
confidences = [rule['confidence'] for rule in rules]
lifts = [rule['lift'] for rule in rules]
lengths = [rule['length'] for rule in rules]

# Create 3D plot
fig = plt.figure(figsize=(14, 10))
ax = fig.add_subplot(111, projection='3d')

# Plot FPGrowth rules (support, confidence, lift)
scatter1 = ax.scatter(np.log(supports), confidences, lengths, 
                      c='blue', s=50, alpha=0.6, label='FPGrowth Rules')

ax.set_xlabel('log(Support)')
ax.set_ylabel('Confidence')
ax.set_zlabel('Length')
ax.set_title('Association Rules: FPGrowth vs NSGA')
ax.legend()
plt.tight_layout()
plt.show()
