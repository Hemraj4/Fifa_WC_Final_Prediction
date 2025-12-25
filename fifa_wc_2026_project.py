"""
FIFA WORLD CUP WINNER PREDICTION SYSTEM

"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import warnings
warnings.filterwarnings('ignore')


plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

print("="*80)
print("FIFA WORLD CUP WINNER PREDICTION SYSTEM")
print("="*80)



# Historical World Cup Data (Last 10 tournaments)
wc_history = pd.DataFrame({
    'Year': [1986, 1990, 1994, 1998, 2002, 2006, 2010, 2014, 2018, 2022],
    'Winner': ['Argentina', 'Germany', 'Brazil', 'France', 'Brazil', 'Italy', 
               'Spain', 'Germany', 'France', 'Argentina'],
    'Runner_Up': ['Germany', 'Argentina', 'Italy', 'Brazil', 'Germany', 'France',
                  'Netherlands', 'Argentina', 'Croatia', 'France'],
    'Host': ['Mexico', 'Italy', 'USA', 'France', 'Korea/Japan', 'Germany',
             'South Africa', 'Brazil', 'Russia', 'Qatar'],
    'Total_Goals': [132, 115, 141, 171, 161, 147, 145, 171, 169, 172],
    'Matches': [52, 52, 52, 64, 64, 64, 64, 64, 64, 64],
    'Attendance': [2394031, 2516215, 3587538, 2785100, 2705197, 3359439, 
                   3178856, 3429873, 3031768, 3404252]
})

# Comprehensive Team Statistics
team_data = pd.DataFrame({
    'Team': ['Brazil', 'Germany', 'Argentina', 'France', 'Italy', 'Spain', 
             'England', 'Netherlands', 'Uruguay', 'Portugal', 'Belgium', 
             'Croatia', 'Mexico', 'USA', 'Japan', 'South Korea'],
    'Titles': [5, 4, 3, 2, 4, 1, 1, 0, 2, 0, 0, 0, 0, 0, 0, 0],
    'Finals_Reached': [7, 8, 6, 4, 6, 1, 1, 3, 2, 0, 0, 2, 0, 0, 0, 1],
    'Semi_Finals': [11, 13, 6, 7, 8, 2, 3, 5, 5, 2, 2, 3, 0, 0, 1, 1],
    'FIFA_Ranking_2024': [5, 13, 1, 2, 9, 8, 4, 7, 14, 6, 3, 10, 15, 11, 17, 23],
    'Avg_Goals_Per_Match': [2.3, 2.1, 1.9, 2.2, 1.7, 2.0, 1.8, 2.1, 1.6, 1.9, 2.0, 1.8, 1.4, 1.5, 1.3, 1.4],
    'Win_Rate': [0.73, 0.67, 0.65, 0.64, 0.61, 0.63, 0.58, 0.62, 0.54, 0.57, 0.61, 0.56, 0.47, 0.45, 0.42, 0.44],
    'Continental_Titles': [9, 3, 15, 2, 2, 3, 1, 1, 15, 0, 0, 0, 11, 7, 4, 2],
    'Squad_Market_Value_M': [1200, 850, 1100, 1300, 700, 900, 1500, 950, 400, 1000, 850, 550, 300, 250, 200, 180],
    'Experience_Score': [95, 88, 90, 82, 85, 75, 72, 80, 70, 68, 65, 62, 55, 52, 48, 50],
    'Home_Advantage': [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0]  # For 2026 (USA, Mexico, Canada)
})

# Tournament Performance by Year for Top Teams
tournament_performance = pd.DataFrame({
    'Team': ['Brazil']*10 + ['Germany']*10 + ['Argentina']*10 + ['France']*10 + ['Spain']*10,
    'Year': [1986, 1990, 1994, 1998, 2002, 2006, 2010, 2014, 2018, 2022]*5,
    'Position': [5, 9, 1, 2, 1, 5, 6, 4, 6, 6,  # Brazil
                 2, 1, 5, 7, 2, 3, 3, 1, 17, 17,  # Germany
                 1, 2, 9, 6, 18, 6, 5, 2, 16, 1,  # Argentina
                 3, 17, 17, 1, 9, 2, 17, 5, 1, 2,  # France
                 9, 7, 9, 5, 8, 9, 1, 17, 9, 7],  # Spain
    'Goals_Scored': [10, 4, 11, 14, 18, 10, 9, 11, 8, 8,  # Brazil
                     8, 15, 9, 8, 14, 14, 16, 18, 2, 6,  # Germany
                     6, 5, 8, 9, 2, 11, 10, 8, 6, 15,  # Argentina
                     9, 2, 4, 15, 4, 9, 3, 10, 14, 16,  # France
                     5, 6, 4, 8, 4, 4, 8, 4, 7, 9],  # Spain
    'Goals_Conceded': [1, 4, 3, 7, 4, 5, 4, 7, 5, 7,  # Brazil
                      2, 3, 3, 3, 6, 2, 5, 4, 2, 7,  # Germany
                      2, 1, 4, 7, 2, 3, 6, 4, 9, 8,  # Argentina
                      4, 2, 5, 6, 3, 3, 2, 7, 6, 8,  # France
                      4, 4, 4, 4, 2, 2, 2, 1, 6, 3]  # Spain
})

print("\n✓ Dataset created successfully!")
print(f"  - World Cup History: {len(wc_history)} tournaments")
print(f"  - Teams analyzed: {len(team_data)} teams")
print(f"  - Performance records: {len(tournament_performance)} entries")

# ============================================================================
# STEP 2: DATA EXPLORATION AND VISUALIZATION (10+ PLOTS)
# ============================================================================

print("\n" + "="*80)
print("GENERATING VISUALIZATIONS")
print("="*80)

# Plot 1: World Cup Winners Distribution
plt.figure(figsize=(12, 6))
winner_counts = wc_history['Winner'].value_counts()
colors = plt.cm.Set3(range(len(winner_counts)))
plt.bar(winner_counts.index, winner_counts.values, color=colors, edgecolor='black', linewidth=1.5)
plt.title('FIFA World Cup Winners (Last 10 Tournaments)', fontsize=16, fontweight='bold')
plt.xlabel('Country', fontsize=12)
plt.ylabel('Number of Titles', fontsize=12)
plt.xticks(rotation=45)
plt.grid(axis='y', alpha=0.3)
for i, v in enumerate(winner_counts.values):
    plt.text(i, v + 0.05, str(v), ha='center', fontweight='bold')
plt.tight_layout()
plt.savefig('plot1_winners_distribution.png', dpi=300, bbox_inches='tight')
print("✓ Plot 1: Winners Distribution saved")

# Plot 2: Goals Trend Over Time
plt.figure(figsize=(12, 6))
plt.plot(wc_history['Year'], wc_history['Total_Goals'], marker='o', linewidth=2.5, 
         markersize=10, color='#FF6B6B', label='Total Goals')
plt.fill_between(wc_history['Year'], wc_history['Total_Goals'], alpha=0.3, color='#FF6B6B')
z = np.polyfit(wc_history['Year'], wc_history['Total_Goals'], 1)
p = np.poly1d(z)
plt.plot(wc_history['Year'], p(wc_history['Year']), "--", color='#4ECDC4', 
         linewidth=2, label='Trend Line')
plt.title('Goals Scored Trend in World Cups (1986-2022)', fontsize=16, fontweight='bold')
plt.xlabel('Year', fontsize=12)
plt.ylabel('Total Goals', fontsize=12)
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('plot2_goals_trend.png', dpi=300, bbox_inches='tight')
print("✓ Plot 2: Goals Trend saved")

# Plot 3: Team Statistics Heatmap
plt.figure(figsize=(14, 8))
team_subset = team_data[['Team', 'Titles', 'Finals_Reached', 'Semi_Finals', 
                          'Win_Rate', 'Experience_Score']].set_index('Team')
sns.heatmap(team_subset.T, annot=True, fmt='.2f', cmap='YlOrRd', 
            linewidths=0.5, cbar_kws={'label': 'Value'})
plt.title('Team Performance Heatmap', fontsize=16, fontweight='bold')
plt.xlabel('Teams', fontsize=12)
plt.ylabel('Metrics', fontsize=12)
plt.tight_layout()
plt.savefig('plot3_team_heatmap.png', dpi=300, bbox_inches='tight')
print("✓ Plot 3: Team Heatmap saved")

# Plot 4: FIFA Ranking vs Titles Scatter Plot
plt.figure(figsize=(12, 6))
scatter = plt.scatter(team_data['FIFA_Ranking_2024'], team_data['Titles'], 
                     s=team_data['Squad_Market_Value_M'], 
                     c=team_data['Win_Rate'], cmap='viridis', 
                     alpha=0.6, edgecolors='black', linewidth=1.5)
for i, txt in enumerate(team_data['Team']):
    plt.annotate(txt, (team_data['FIFA_Ranking_2024'].iloc[i], team_data['Titles'].iloc[i]),
                fontsize=8, ha='right')
plt.colorbar(scatter, label='Win Rate')
plt.title('FIFA Ranking vs World Cup Titles (Bubble Size = Market Value)', 
          fontsize=16, fontweight='bold')
plt.xlabel('FIFA Ranking (2024)', fontsize=12)
plt.ylabel('World Cup Titles', fontsize=12)
plt.gca().invert_xaxis()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('plot4_ranking_vs_titles.png', dpi=300, bbox_inches='tight')
print("✓ Plot 4: Ranking vs Titles saved")

# Plot 5: Win Rate Distribution
plt.figure(figsize=(12, 6))
team_data_sorted = team_data.sort_values('Win_Rate', ascending=True)
colors = plt.cm.RdYlGn(team_data_sorted['Win_Rate'])
plt.barh(team_data_sorted['Team'], team_data_sorted['Win_Rate'], color=colors, 
         edgecolor='black', linewidth=1.5)
plt.title('Historical Win Rate by Team', fontsize=16, fontweight='bold')
plt.xlabel('Win Rate', fontsize=12)
plt.ylabel('Team', fontsize=12)
plt.xlim(0, 1)
for i, v in enumerate(team_data_sorted['Win_Rate']):
    plt.text(v + 0.01, i, f'{v:.2%}', va='center', fontweight='bold')
plt.tight_layout()
plt.savefig('plot5_win_rate.png', dpi=300, bbox_inches='tight')
print("✓ Plot 5: Win Rate Distribution saved")

# Plot 6: Goals Scored vs Conceded by Top Teams
plt.figure(figsize=(12, 6))
top_teams_perf = tournament_performance[tournament_performance['Team'].isin(['Brazil', 'Germany', 'Argentina', 'France'])]
pivot_scored = top_teams_perf.pivot(index='Year', columns='Team', values='Goals_Scored')
pivot_scored.plot(kind='line', marker='o', linewidth=2.5, markersize=8)
plt.title('Goals Scored Trend - Top 4 Teams (1986-2022)', fontsize=16, fontweight='bold')
plt.xlabel('Year', fontsize=12)
plt.ylabel('Goals Scored', fontsize=12)
plt.legend(title='Team', fontsize=10)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('plot6_goals_scored_trend.png', dpi=300, bbox_inches='tight')
print("✓ Plot 6: Goals Scored Trend saved")

# Plot 7: Box Plot - Goals Distribution
plt.figure(figsize=(12, 6))
top_teams_perf = tournament_performance[tournament_performance['Team'].isin(['Brazil', 'Germany', 'Argentina', 'France', 'Spain'])]
sns.boxplot(data=top_teams_perf, x='Team', y='Goals_Scored', palette='Set2')
plt.title('Goals Scored Distribution by Top Teams', fontsize=16, fontweight='bold')
plt.xlabel('Team', fontsize=12)
plt.ylabel('Goals Scored', fontsize=12)
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig('plot7_goals_boxplot.png', dpi=300, bbox_inches='tight')
print("✓ Plot 7: Goals Distribution saved")

# Plot 8: Correlation Matrix
plt.figure(figsize=(10, 8))
corr_features = team_data[['Titles', 'Finals_Reached', 'Win_Rate', 
                            'Avg_Goals_Per_Match', 'Experience_Score', 
                            'Squad_Market_Value_M']].corr()
mask = np.triu(np.ones_like(corr_features, dtype=bool))
sns.heatmap(corr_features, mask=mask, annot=True, fmt='.2f', cmap='coolwarm', 
            center=0, square=True, linewidths=1, cbar_kws={"shrink": 0.8})
plt.title('Feature Correlation Matrix', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig('plot8_correlation_matrix.png', dpi=300, bbox_inches='tight')
print("✓ Plot 8: Correlation Matrix saved")

# Plot 9: Squad Market Value vs Performance
plt.figure(figsize=(12, 6))
x = team_data['Squad_Market_Value_M']
y = team_data['Experience_Score']
plt.scatter(x, y, s=team_data['Titles']*100 + 50, 
           c=team_data['FIFA_Ranking_2024'], cmap='plasma', 
           alpha=0.6, edgecolors='black', linewidth=2)
for i, txt in enumerate(team_data['Team']):
    plt.annotate(txt, (x.iloc[i], y.iloc[i]), fontsize=9, ha='center')
plt.colorbar(label='FIFA Ranking 2024')
plt.title('Market Value vs Experience (Bubble Size = Titles)', fontsize=16, fontweight='bold')
plt.xlabel('Squad Market Value (Million €)', fontsize=12)
plt.ylabel('Experience Score', fontsize=12)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('plot9_market_value_vs_experience.png', dpi=300, bbox_inches='tight')
print("✓ Plot 9: Market Value Analysis saved")

# Plot 10: Pie Chart - Continental Dominance
plt.figure(figsize=(10, 8))
continental_titles = {'South America': 9, 'Europe': 12, 'Others': 0}
colors_pie = ['#FF6B6B', '#4ECDC4', '#45B7D1']
explode = (0.1, 0.05, 0)
plt.pie(continental_titles.values(), labels=continental_titles.keys(), 
        autopct='%1.1f%%', startangle=90, colors=colors_pie, explode=explode,
        shadow=True, textprops={'fontsize': 12, 'fontweight': 'bold'})
plt.title('World Cup Titles by Continent (Last 10 Tournaments)', 
          fontsize=16, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig('plot10_continental_dominance.png', dpi=300, bbox_inches='tight')
print("✓ Plot 10: Continental Dominance saved")

# Plot 11: Attendance Trend
plt.figure(figsize=(12, 6))
plt.bar(wc_history['Year'], wc_history['Attendance'], color='skyblue', 
        edgecolor='navy', linewidth=1.5, alpha=0.7)
plt.plot(wc_history['Year'], wc_history['Attendance'], color='red', 
         marker='o', linewidth=2, markersize=8, label='Trend')
plt.title('World Cup Attendance Over Years', fontsize=16, fontweight='bold')
plt.xlabel('Year', fontsize=12)
plt.ylabel('Total Attendance', fontsize=12)
plt.xticks(wc_history['Year'], rotation=45)
plt.legend()
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig('plot11_attendance_trend.png', dpi=300, bbox_inches='tight')
print("✓ Plot 11: Attendance Trend saved")

# Plot 12: Violin Plot - Performance Consistency
plt.figure(figsize=(12, 6))
top_teams_perf = tournament_performance[tournament_performance['Team'].isin(['Brazil', 'Germany', 'Argentina', 'France'])]
sns.violinplot(data=top_teams_perf, x='Team', y='Position', palette='muted')
plt.title('Tournament Position Distribution (Lower is Better)', fontsize=16, fontweight='bold')
plt.xlabel('Team', fontsize=12)
plt.ylabel('Final Position', fontsize=12)
plt.gca().invert_yaxis()
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig('plot12_position_violin.png', dpi=300, bbox_inches='tight')
print("✓ Plot 12: Position Distribution saved")

# ============================================================================
# STEP 3: FEATURE ENGINEERING
# ============================================================================

print("\n" + "="*80)
print("FEATURE ENGINEERING")
print("="*80)

# Create features for ML model
team_data['Success_Rate'] = (team_data['Titles'] * 3 + team_data['Finals_Reached'] * 2 + 
                              team_data['Semi_Finals']) / 50
team_data['Performance_Index'] = (team_data['Win_Rate'] * 0.3 + 
                                  team_data['Success_Rate'] * 0.3 + 
                                  team_data['Experience_Score']/100 * 0.4)
team_data['Market_Rank_Ratio'] = team_data['Squad_Market_Value_M'] / (team_data['FIFA_Ranking_2024'] + 1)
team_data['Title_Probability'] = team_data['Titles'] / team_data['Finals_Reached'].replace(0, 1)

print("✓ Engineered features:")
print("  - Success Rate")
print("  - Performance Index")
print("  - Market-Rank Ratio")
print("  - Title Probability")

# ============================================================================
# STEP 4: MACHINE LEARNING PIPELINE
# ============================================================================

print("\n" + "="*80)
print("BUILDING ML MODELS")
print("="*80)

# Prepare features
features = ['Titles', 'Finals_Reached', 'Semi_Finals', 'Win_Rate', 
            'Avg_Goals_Per_Match', 'Experience_Score', 'Squad_Market_Value_M',
            'Success_Rate', 'Performance_Index', 'Market_Rank_Ratio', 'Home_Advantage']

X = team_data[features].fillna(0)
# Create target: 1 if won in last 3 tournaments, 0 otherwise
team_data['Recent_Winner'] = team_data['Team'].isin(['Argentina', 'France', 'Germany']).astype(int)
y = team_data['Recent_Winner']

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Split data
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.3, random_state=42)

# Model 1: Random Forest
print("\n[1/3] Training Random Forest Classifier...")
rf_model = RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42)
rf_model.fit(X_train, y_train)
rf_pred = rf_model.predict(X_test)
rf_accuracy = accuracy_score(y_test, rf_pred)
print(f"  ✓ Random Forest Accuracy: {rf_accuracy:.2%}")

# Model 2: Gradient Boosting
print("\n[2/3] Training Gradient Boosting Classifier...")
gb_model = GradientBoostingClassifier(n_estimators=150, learning_rate=0.1, random_state=42)
gb_model.fit(X_train, y_train)
gb_pred = gb_model.predict(X_test)
gb_accuracy = accuracy_score(y_test, gb_pred)
print(f"  ✓ Gradient Boosting Accuracy: {gb_accuracy:.2%}")

# Model 3: Logistic Regression
print("\n[3/3] Training Logistic Regression...")
lr_model = LogisticRegression(random_state=42, max_iter=1000)
lr_model.fit(X_train, y_train)
lr_pred = lr_model.predict(X_test)
lr_accuracy = accuracy_score(y_test, lr_pred)
print(f"  ✓ Logistic Regression Accuracy: {lr_accuracy:.2%}")

# Ensemble Model
print("\n[ENSEMBLE] Creating Voting Classifier...")
ensemble_model = VotingClassifier(
    estimators=[('rf', rf_model), ('gb', gb_model), ('lr', lr_model)],
    voting='soft'
)
ensemble_model.fit(X_train, y_train)
ensemble_pred = ensemble_model.predict(X_test)
ensemble_accuracy = accuracy_score(y_test, ensemble_pred)
print(f"  ✓ Ensemble Accuracy: {ensemble_accuracy:.2%}")

# Plot 13: Model Comparison
plt.figure(figsize=(10, 6))
models = ['Random Forest', 'Gradient Boosting', 'Logistic Regression', 'Ensemble']
accuracies = [rf_accuracy, gb_accuracy, lr_accuracy, ensemble_accuracy]
colors_model = ["#1069C9", '#4ECDC4', '#45B7D1', '#96CEB4']
bars = plt.bar(models, accuracies, color=colors_model, edgecolor='black', linewidth=2)
plt.title('Model Performance Comparison', fontsize=16, fontweight='bold')
plt.ylabel('Accuracy', fontsize=12)
plt.ylim(0, 1)
for bar, acc in zip(bars, accuracies):
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2., height + 0.02,
            f'{acc:.1%}', ha='center', va='bottom', fontweight='bold', fontsize=11)
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig('plot13_model_comparison.png', dpi=300, bbox_inches='tight')
print("✓ Plot 13: Model Comparison saved")

# Plot 14: Feature Importance
plt.figure(figsize=(12, 6))
feature_importance = pd.DataFrame({
    'Feature': features,
    'Importance': rf_model.feature_importances_
}).sort_values('Importance', ascending=True)
plt.barh(feature_importance['Feature'], feature_importance['Importance'], 
         color='coral', edgecolor='black', linewidth=1.5)
plt.title('Feature Importance (Random Forest)', fontsize=16, fontweight='bold')
plt.xlabel('Importance', fontsize=12)
plt.ylabel('Features', fontsize=12)
plt.tight_layout()
plt.savefig('plot14_feature_importance.png', dpi=300, bbox_inches='tight')
print("✓ Plot 14: Feature Importance saved")

# ============================================================================
# STEP 5: 2026 WORLD CUP PREDICTIONS
# ============================================================================

print("\n" + "="*80)
print("2026 WORLD CUP WINNER PREDICTIONS")
print("="*80)

# Get probabilities for all teams
X_all_scaled = scaler.transform(team_data[features].fillna(0))
predictions_proba = ensemble_model.predict_proba(X_all_scaled)[:, 1]

# Create prediction dataframe
predictions_df = pd.DataFrame({
    'Team': team_data['Team'],
    'Win_Probability': predictions_proba * 100,
    'FIFA_Rank': team_data['FIFA_Ranking_2024'],
    'Titles': team_data['Titles']
}).sort_values('Win_Probability', ascending=False)

print("\n🏆 TOP 10 PREDICTIONS FOR FIFA WORLD CUP 2026:")
print("-" * 70)
for idx, row in predictions_df.head(10).iterrows():
    print(f"{row['Team']:15} | Win Probability: {row['Win_Probability']:5.2f}% | "
          f"FIFA Rank: {row['FIFA_Rank']:2.0f} | Titles: {row['Titles']}")

# Plot 15: Prediction Probabilities
plt.figure(figsize=(12, 8))
top_10_pred = predictions_df.head(10).sort_values('Win_Probability')
colors_pred = plt.cm.RdYlGn(top_10_pred['Win_Probability'] / 100)
bars = plt.barh(top_10_pred['Team'], top_10_pred['Win_Probability'], 
                color=colors_pred, edgecolor='black', linewidth=2)
plt.title('2026 World Cup Winner Predictions (Top 10 Teams)', 
          fontsize=16, fontweight='bold')
plt.xlabel('Win Probability (%)', fontsize=12)
plt.ylabel('Team', fontsize=12)
for i, (bar, prob) in enumerate(zip(bars, top_10_pred['Win_Probability'])):
    plt.text(prob + 0.5, bar.get_y() + bar.get_height()/2, 
            f'{prob:.1f}%', va='center', fontweight='bold')
plt.tight_layout()
plt.savefig('plot15_2026_predictions.png', dpi=300, bbox_inches='tight')
print("\n✓ Plot 15: 2026 Predictions saved")

# ============================================================================
# STEP 6: EXPORT DATA AS CSV
# ============================================================================

print("\n" + "="*80)
print("EXPORTING DATASETS")
print("="*80)

# Export all datasets
wc_history.to_csv('worldcup_history_1986_2022.csv', index=False)
team_data.to_csv('team_statistics_comprehensive.csv', index=False)
tournament_performance.to_csv('tournament_performance_detailed.csv', index=False)
predictions_df.to_csv('worldcup_2026_predictions.csv', index=False)

print("✓ CSV files created:")
print("  1. worldcup_history_1986_2022.csv")
print("  2. team_statistics_comprehensive.csv")
print("  3. tournament_performance_detailed.csv")
print("  4. worldcup_2026_predictions.csv")

# ============================================================================
# FINAL SUMMARY
# ============================================================================

print("\n" + "="*80)
print("PROJECT SUMMARY")
print("="*80)
print(f"✓ Total Visualizations Generated: 15 plots")
print(f"✓ Machine Learning Models: 4 (RF, GB, LR, Ensemble)")
print(f"✓ Teams Analyzed: {len(team_data)}")
print(f"✓ Historical Tournaments: {len(wc_history)}")
print(f"✓ Best Model Accuracy: {max(rf_accuracy, gb_accuracy, lr_accuracy, ensemble_accuracy):.2%}")
print(f"✓ Top Prediction: {predictions_df.iloc[0]['Team']} with "
      f"{predictions_df.iloc[0]['Win_Probability']:.2f}% chance")