import pandas as pd
import matplotlib.pyplot as plt

# Load attendance
df = pd.read_csv("attendance.csv")

# Convert date column
df['Date'] = pd.to_datetime(df['Date'])

# Count attendance per day
attendance_count = df.groupby(df['Date'].dt.date).count()

# Plot graph
plt.figure()
attendance_count['Name'].plot(kind='bar')
plt.title("Daily Attendance")
plt.xlabel("Date")
plt.ylabel("Number of Students")
plt.xticks(rotation=45)

plt.tight_layout()
plt.show()