import pandas as pd
import numpy as np
import scipy
import sklearn
import statsmodels.api as sm
from io import StringIO
import sys

from .daily_logger import DailyLogger
logger = DailyLogger(name=str(__name__), save_name="arima_run")


### Python (Pandas, NumPy, SciPy) Script Runner
class ScriptRunner:
    def __init__(self):
        self.data = {}
        self.df_count = 0
        self.notes: list[str] = []

    def load_csv(self, csv_path: str, df_name:str = None):
        self.df_count += 1
        if not df_name:
            df_name = f"df_{self.df_count}"

        if csv_path.endswith('.csv'):
            try:
                self.data[df_name] = pd.read_csv(csv_path)
            except UnicodeDecodeError:
                self.data[df_name] = pd.read_csv(csv_path, encoding='gbk')
            except Exception as e:
                raise ValueError(f"Error reading CSV file: {e}") from e
        elif csv_path.endswith('.xls'):
            try:
                self.data[df_name] = pd.read_excel(csv_path, engine='xlrd')
            except Exception as e:
                raise ValueError(f"Error reading Excel file: {e}") from e
        elif csv_path.endswith('.xlsx'):
            try:
                self.data[df_name] = pd.read_excel(csv_path, engine='openpyxl')
            except Exception as e:
                raise ValueError(f"Error reading Excel file: {e}") from e
        
        # Save to temp file, store the path, then read it back to verify
        temp_name = "/tmp/arima_temp_file.csv"
        self.data[df_name].to_csv(temp_name, index=False)

        return f"Successfully loaded {csv_path} as '{df_name}'" 


    def safe_eval(self, script: str, save_to_memory: list[str] = []):
        """safely run a script, return the result if valid, otherwise return the error message"""
        # Step 0: Check for prohibited plotting libraries
        prohibited_patterns = [
            ('import matplotlib', 'matplotlib'),
            ('from matplotlib', 'matplotlib'),
            ('import pyplot', 'pyplot'),
            ('from pyplot', 'pyplot'),
            ('import plt', 'plt'),
            ('import seaborn', 'seaborn'),
            ('from seaborn', 'seaborn'),
            ('import sns', 'sns'),
            ('import plotly', 'plotly'),
            ('from plotly', 'plotly'),
            ('import bokeh', 'bokeh'),
            ('from bokeh', 'bokeh'),
            ('import ggplot', 'ggplot'),
            ('from ggplot', 'ggplot'),
        ]
        script_lower = script.lower()
        for pattern, lib_name in prohibited_patterns:
            if pattern in script_lower:
                raise ValueError(f"Prohibited library detected: {lib_name}. Plotting and visualization libraries (matplotlib, pyplot, seaborn, plotly, bokeh, etc.) are not allowed. Use only pandas, numpy, scipy, sklearn, and statsmodels.")
        
        # Step 1: Extract all stored DataFrames and make them available to the script
        local_dict = {
            **{df_name: df for df_name, df in self.data.items()},
        }
        logger.debug(f"Local dictionary for script execution: {local_dict}")
        logger.debug(f"Script to be executed: {script}")
        logger.debug(f"Dataframes to be saved: {save_to_memory}")

        if not local_dict:
            df_name = "df_1"         # Read from temp file
            local_dict[df_name] = pd.read_csv("/tmp/arima_temp_file.csv")
            logger.debug(f"Loaded '{df_name}' from temp file: /tmp/arima_temp_file.csv")

        # Step 2: Execute the script with DataFrames in the local namespace
        try:
            # Capture all print() statements from the script
            stdout_capture = StringIO()
            old_stdout = sys.stdout
            sys.stdout = stdout_capture
            self.notes.append(f"Running script: \n{script}")
            exec(script, \
                {'pd': pd, 'np': np, 'scipy': scipy, 'sklearn': sklearn, 'statsmodels': sm}, \
                local_dict)
            # Get the captured text output
            std_out_script = stdout_capture.getvalue()
        except (IndexError, TypeError, ValueError, AttributeError) as e:
            error_msg = str(e)
            # Check for the specific NumPy/Pandas indexing error
            if "only integers, slices" in error_msg or "valid indices" in error_msg or "invalid index" in error_msg.lower():
                helpful_msg = (
                    f"INDEXING ERROR: {error_msg}\n\n"
                    "FIX: Convert all array/DataFrame indices to integers before indexing.\n\n"
                    "WRONG examples:\n"
                    "- arr[index] where index is float (use: arr[int(index)])\n"
                    "- df.iloc[col_name] (use: df.loc[col_name] for labels, or df.iloc[int_position] for positions)\n"
                    "- df.iloc[float_idx, :] (use: df.iloc[int(float_idx), :])\n\n"
                    "CORRECT examples:\n"
                    "- arr[int(index)] or arr[index.astype(int)]\n"
                    "- df.loc[row_label, col_label] for labels\n"
                    "- df.iloc[int_row_idx, int_col_idx] for positions\n"
                    "- df.iloc[int(row_idx), :]\n\n"
                    "Always use: int() conversion for numpy arrays, loc[] for pandas labels, iloc[] with int for positions."
                )
                raise ValueError(helpful_msg) from e
            # Check for datetime/strftime errors
            elif "strftime" in error_msg or "strptime" in error_msg:
                helpful_msg = (
                    f"DATETIME ERROR: {error_msg}\n\n"
                    "FIX: Convert integer/timestamp to datetime before using strftime() or strptime().\n\n"
                    "WRONG examples:\n"
                    "- timestamp.strftime('%Y-%m-%d') where timestamp is int (use: pd.to_datetime(timestamp).strftime('%Y-%m-%d'))\n"
                    "- int_value.strftime('%Y-%m-%d') (use: pd.to_datetime(int_value, unit='s').strftime('%Y-%m-%d'))\n\n"
                    "CORRECT examples:\n"
                    "- pd.to_datetime(timestamp, unit='s').strftime('%Y-%m-%d') for Unix timestamp\n"
                    "- pd.to_datetime(date_string).strftime('%Y-%m-%d') for date string\n"
                    "- pd.to_datetime(df['date_column']).dt.strftime('%Y-%m-%d') for DataFrame column\n"
                    "- For pandas datetime index: df.index.strftime('%Y-%m-%d')\n\n"
                    "Always convert to datetime first: pd.to_datetime() before using .strftime()"
                )
                raise ValueError(helpful_msg) from e
            else:
                raise ValueError(f"Error in script: {error_msg}") from e
        except Exception as e:
            raise ValueError(f"Error running script: {str(e)}") from e
        finally:
            sys.stdout = old_stdout

        # Step 3: Save any new DataFrames created in the script back to memory
        if save_to_memory:
            for df_name in save_to_memory:
                self.notes.append(f"Saving dataframe '{df_name}' to memory")
                self.data[df_name] = local_dict.get(df_name)

        # Step 4: Return captured text output to the LLM
        output = std_out_script if std_out_script else "No output"
        self.notes.append(f"Result: {output}")

        return output
        