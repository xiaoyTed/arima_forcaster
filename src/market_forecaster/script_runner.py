import pandas as pd
import numpy as np
import scipy
import sklearn
import statsmodels.api as sm
from io import StringIO
import sys
import os

from .daily_logger import create_daily_logger
logger = create_daily_logger(name="script_runner", log_dir="logs", level="DEBUG", max_days=7)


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


    def safe_eval(self, script: str, save_to_memory: list[str] = []):
        """safely run a script, return the result if valid, otherwise return the error message"""
        # Step 1: Extract all stored DataFrames and make them available to the script
        local_dict = {
            **{df_name: df for df_name, df in self.data.items()},
        }
        logger.debug(f"Local dictionary for script execution: {local_dict}")
        logger.debug(f"Script to be executed: {script}")
        logger.debug(f"Dataframes to be saved: {save_to_memory}")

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
        except Exception as e:
            raise ValueError(f"Error running script: {str(e)}") from e
            raise McpError(INTERNAL_ERROR, f"Error running script: {str(e)}") from e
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
        
        # This return statement sends the captured output back to the LLM
        # via the MCP protocol as a TextContent response
        return [
            TextContent(type="text", text=f"print out result: {output}")
        ]