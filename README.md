# AI Powered Full Data Analysis App 📊

This is a complete, advanced Data Analysis project built with Streamlit. It allows stakeholders to seamlessly load data, clean it, visualize it interactively, and generate a comprehensive HTML report with a single click.

## Features ✨
1. **Upload & Overview**: Automatically process CSV/Excel files and extract key metrics (total rows, missing values, datatypes).
2. **Data Cleaning Studio**: Fill missing values using Mean/Median/Mode or custom values. Remove duplicate rows.
3. **Interactive Visualizations**: Powerful Plotly charts for Univariate (Distributions, Counts), Bivariate (Scatter, Line, Bar, Box), and Correlation Matrices.
4. **Automated Stakeholder Report**: Generate a full Pandas-Profiling HTML report that can be interacted with inside the app and downloaded for stakeholders.
5. **Download Center**: Download cleaned datasets and generated reports directly to your local machine.

## How to Run Locally 🚀

### Prerequisites
Make sure you have Python installed (Python 3.8+ recommended).

### 1. Create a Virtual Environment (Recommended)
```bash
python -m venv venv
```
Activate it:
- Windows: `venv\Scripts\activate`
- macOS/Linux: `source venv/bin/activate`

### 2. Install Dependencies
Run the following command to install all required libraries:
```bash
pip install -r requirements.txt
```

### 3. Run the App
Launch the Streamlit dashboard by running:
```bash
streamlit run app.py
```
The app will automatically open in your default web browser at `http://localhost:8501`.

## Tech Stack 🛠️
- **Frontend/Backend Framework**: [Streamlit](https://streamlit.io/)
- **Data Manipulation**: [Pandas](https://pandas.pydata.org/), [NumPy](https://numpy.org/)
- **Visualizations**: [Plotly](https://plotly.com/python/)
- **Automated Reporting**: [ydata-profiling](https://github.com/ydataai/ydata-profiling)
