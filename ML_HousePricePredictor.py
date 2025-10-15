import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pylab as plt

# -------------------- Step 1: Load data and train model --------------------
df = pd.read_csv('Predict_House.csv')

X = df[['Area', 'Bedrooms', 'Location_Score']]
Y = df[['Price']]                          

X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, Y_train)

Y_predict = model.predict(X_test)

print(f"MSE: {mean_squared_error(Y_test, Y_predict):.2f}")
print(f"R2 Score: {r2_score(Y_test, Y_predict):.3f}")

# -------------------- Step 2: Function to predict house price --------------------
def house_price_model(area, bedrooms, location_score):
    new_data = pd.DataFrame([[area, bedrooms, location_score]],columns=['Area', 'Bedrooms', 'Location_Score'])
    return model.predict(new_data)[0][0]

# -------------------- Step 3: Function to show plots --------------------
def showPlot(predicted, area, bedrooms, location_score):
    while True:
        print("\nChoose a plot type:")
        print("1. Area vs Price")
        print("2. Bedrooms vs Price")
        print("3. Location Score vs Price")
        print("4. Actual vs Predicted Price")
        print("5. Exit Plot Menu")
        choice = int(input("Enter your choice: "))

        if choice == 1:
            avg_price = X_train.copy()
            avg_price["Price"] = Y_train["Price"].values
            avg_price = avg_price.groupby("Area")["Price"].mean().reset_index()
            avg_price['Price'] = avg_price['Price'].round(2)
            plt.figure(figsize=(10,5))

            plt.bar(avg_price["Area"], avg_price["Price"], width=110, color='skyblue', label='Actual Price')
            if predicted is not None and area is not None:
                plt.bar(area, predicted, width=90, color='red', label='Your Prediction')

            ticks = list(avg_price["Area"])
            if area is not None and area not in ticks:
                ticks.append(area)
            plt.xticks(sorted(ticks), rotation=40)
            plt.title("Area vs Price Comparison")
            plt.xlabel("Area (sq ft)")
            plt.ylabel("Price (Lakhs)")
            plt.legend()
            plt.tight_layout()
            plt.show()

        elif choice == 2:
            avg_price = df.groupby('Bedrooms')['Price'].mean().reset_index()
            avg_price['Price'] = avg_price['Price'].round(2)
            plt.figure(figsize=(8,5))

            bar_width = 0.4
            plt.bar(avg_price['Bedrooms'], avg_price['Price'], width=bar_width, color='skyblue', label='Actual Price')
            if predicted is not None and bedrooms is not None:
                plt.bar(bedrooms, predicted, width=bar_width, color='red', label='Your Prediction')

            ticks = list(avg_price['Bedrooms'])
            if bedrooms is not None and bedrooms not in ticks:
                ticks.append(bedrooms)
            plt.xticks(sorted(ticks))
            plt.title('Bedrooms vs Price Comparison')
            plt.xlabel('Bedrooms')
            plt.ylabel('Price (Lakhs)')
            plt.legend()
            plt.tight_layout()
            plt.show()

        elif choice == 3:
            data = X_train.copy()
            data['Price'] = Y_train['Price'].values
            avg_price = data.groupby('Location_Score')['Price'].mean().reset_index()
            avg_price['Price'] = avg_price['Price'].round(2)
            plt.figure(figsize=(8,5))

            all_scores = list(avg_price['Location_Score'])
            if area is not None and area not in all_scores:
                all_scores.append(area)
            all_scores = sorted(all_scores)
            positions = list(range(len(all_scores)))
            heights = [float(avg_price[avg_price['Location_Score']==s]['Price'].iloc[0]) if s in avg_price['Location_Score'].values else 0 for s in all_scores]

            bar_width = 0.4
            plt.bar(positions, heights, width=bar_width, color='skyblue', label='Actual Price')
            if predicted is not None and area is not None:
                user_index = all_scores.index(area)
                plt.bar(user_index, predicted, width=bar_width, color='red', label='Your Prediction')

            plt.xticks(positions, all_scores)
            plt.title('Location Score vs Price Comparison')
            plt.xlabel('Location Score')
            plt.ylabel('Price (Lakhs)')
            plt.legend()
            plt.tight_layout()
            plt.show()

        elif choice == 4:
            plt.figure(figsize=(10,5))
            plt.plot(Y_train.values, label='Actual Price', color='skyblue', marker='o')
            if predicted is not None:
                plt.plot(predicted, label='Predicted Price', color='red', marker='x')
                plt.axhline(y=predicted, color='red', linewidth=1, linestyle='--')  # simple horizontal line
            plt.title("Actual vs Predicted Price")
            plt.xlabel("Index")
            plt.ylabel("Price (Lakhs)")
            plt.legend()
            plt.tight_layout()
            plt.show()

        elif choice == 5:
            print("Exiting Plot Menu.")
            break

        else:
            print("Invalid choice. Please enter 1-5.")

# -------------------- Step 4: Main Program --------------------
predicted = None
area = None
bedrooms = None
location_score = None

while True:
    print("\nWelcome to the House Price Predictor!")
    print("1. Predict House Price")
    print("2. Show Data Plot")
    print("3. Exit")

    user_input = int(input("Choose an option: "))

    if user_input == 1:
        area = float(input("Enter Area (sq ft): "))
        bedrooms = int(input("Enter Bedrooms: "))
        location_score = float(input("Enter Location Score: "))

        predicted_house_price = house_price_model(area, bedrooms, location_score)
        predicted = round(predicted_house_price, 2)
        print(f"Predicted House Price: ₹{predicted} Lakhs")

    elif user_input == 2:
        showPlot(predicted, area, bedrooms, location_score)

    elif user_input == 3:
        print("Exiting Program. Goodbye!")
        break

    else:
        print("Invalid option! Try again.")
