from enum import Enum
from typing import Optional, List, Any
import os

## import mcp server
from mcp.server.models import InitializationOptions
from mcp.types import (
    TextContent,
    Tool,
    Resource,
    Prompt,
    PromptArgument,
    EmbeddedResource,
    GetPromptResult,
    PromptMessage,
)
from mcp.server import NotificationOptions, Server
from mcp.shared.exceptions import McpError
from mcp.types import ErrorData, INTERNAL_ERROR, INVALID_PARAMS, METHOD_NOT_FOUND
from pydantic import AnyUrl
import mcp.server.stdio
from pydantic import BaseModel

## import common data analysis libraries
import pandas as pd
import numpy as np
import statsmodels.api as sm
import json

from .script_runner import ScriptRunner
from .data_analysis import TimeSeriesAnalyzer
from .arima_model import ARIMAModel
from .vector_arima_model import VectorARIMAModel
from .vector_data_analysis import VectorTimeSeriesAnalyzer
from .daily_logger import DailyLogger

logger = DailyLogger(name=str(__name__), save_name="arima_run", level="DEBUG")

SERVER_USER_ID: str | None = None


def _ns_id(model_id: str) -> str:
    """
    Namespace a model id with the server's user/session id (if provided) to avoid
    collisions on disk between different MCP clients/users.
    """
    if SERVER_USER_ID:
        return f"{SERVER_USER_ID}_{model_id}"
    return model_id


def _mcp_error(message: str, *, code: int = INTERNAL_ERROR, data: Any | None = None) -> McpError:
    """Create an McpError compatible with mcp>=1.7 (expects ErrorData, not str)."""
    return McpError(ErrorData(code=code, message=message, data=data))


def _to_bool(value: Any) -> bool:
    """Convert value to boolean, handling string representations."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.lower() in ('true', '1', 'yes', 'on')
    return bool(value)

### Prompt templates
class DataExplorationPrompts(str, Enum):
    EXPLORE_DATA = "explore-data"

class PromptArgs(str, Enum):
    CSV_PATH = "csv_path"
    TOPIC = "topic"
    FRRQUENCY = "frequency"


PROMPT_TEMPLATE = """
You are a professional Data Scientist tasked with time series data analysis and forecasting.
First, load the CSV file from the following path:

<csv_path>
{csv_path}
</csv_path>

Your analysis should use the following frequency for time series data:
<frequency>
{frequency}
</frequency>

Your analysis should focus on the following topic:

<analysis_topic>
{topic}
</analysis_topic>

You have access to the following tools for your analysis:
1. load_csv: Use this to load the CSV file.
2. run-script: Use this to execute Python scripts on the MCP server.
3. analysis: Use this to analyze the time series data.
4. arima_fitter: Use this to fit the ARIMA model.
5. arima_forecast: Use this to forecast the time series data.

Please follow these steps carefully:

1. Load the CSV file using the load_csv tool.

2. Explore the dataset. Use analysis tool include "Time Series Analysis Tool", "Vector Time Series Analysis Tool" to provide a brief summary of its time series features.like frequency, trend, seasonality, etc.if there are multiple data columdn use Vector Time Series Analysis Tool to analyze the vector time series data, else use Time Series Analysis Tool to analyze the single time series data.

3. To do parameter selection before fitting time series model. Make sure to use the analysis results to guide the parameter selection.

4. if request by user who want to do further step analysis, list 5 questions related to the analysis topic, and evaluate each question against the following criteria:

5. For each question, follow these steps:
   a. Wrap your thought process in <analysis_planning> tags:
      - How can I structure the Python script to efficiently answer this question?
      - What data preprocessing steps are necessary?
      - How can I limit the output size to ensure stability?
      - Outline the main steps the script will follow

Please begin your analysis by loading the CSV file and providing an initial exploration of the dataset.

## remark
Do not plot any charts or graphs during the analysis and in the response to the user.
STRICTLY PROHIBITED: Do NOT use matplotlib, pyplot, seaborn, plotly, or any plotting/visualization libraries. These libraries are not available and will cause errors. Use only pandas, numpy, scipy, sklearn, and statsmodels for data analysis.
"""


### Data Exploration Tools Description & Schema
class DataExplorationTools(str, Enum):
    LOAD_CSV = "load_csv"
    RUN_SCRIPT = "run_script"
    ANALYSIS = "analysis"
    VECTOR_ANALYSIS = "vector_analysis"
    ARIMA_FITTER = "arima_fitter"
    ARIMA_FORECAST = "arima_forecast"
    VECTOR_ARIMA_FITTER = "vector_arima_fitter"
    VECTOR_ARIMA_FORECAST = "vector_arima_forecast"

LOAD_CSV_TOOL_DESCRIPTION = """
Load CSV File Tool

Purpose:
Load a local CSV file into a DataFrame.

Usage Notes:
	•	If a df_name is not provided, the tool will automatically assign names sequentially as df_1, df_2, and so on.
"""

class LoadCsv(BaseModel):
    csv_path: str
    df_name: Optional[str] = None


Time_Series_Analysis_TOOL_DESCRIPTION = """
Time Series Analysis Tool

Purpose:
Analyze time series data using PACF, ACF, and stationarity tests. Use this tool to do parmameter selection for time series forecasting models.

Args description:
- csv_path: The path to the csv file
- frequency: The frequency for time series data (D, MS, Y, etc.)

"""

class Analysis(BaseModel):
    csv_path: str
    frequency: str = 'MS'

Arima_Fitter_TOOL_DESCRIPTION = """
Fit ARIMA model with parameter from time series analysis tool.

Args description:
- csv_path: The path to the csv file
- max_p: The maximum AR order
- max_d: The maximum differencing order
- max_q: The maximum MA order
- seasonal: Whether to use seasonal ARIMA
"""
class ArimaFitter(BaseModel):
    csv_path: str
    max_p: int = 1
    max_d: int = 0
    max_q: int = 0
    seasonal: bool

Arima_Forecast_TOOL_DESCRIPTION = """
Generate forecasts using fitted ARIMA model

Args description:
- periods: The number of periods to forecast
- confidence_level: The confidence level for the forecast
- frequency: The frequency for time series data (D, MS, Y, etc.)
"""
class ArimaForecast(BaseModel):
    periods: int = 6
    confidence_level: float = 0.85
    frequency: str = 'MS'

Vector_Analysis_TOOL_DESCRIPTION = """
Vector Time Series Analysis Tool

Purpose:
Analyze vector time series data using kpss, coint_johansen, and stationarity tests. Use this tool to do parmameter selection for vector time series forecasting models.
"""
class VectorAnalysis(BaseModel):
    data_path: str
    frequency: str = 'MS'

Vector_Arima_Fitter_TOOL_DESCRIPTION = """
Fit Vector ARIMA model with parameter from vector time series analysis tool.

Args description:
- data_path: The path to the csv file
- value_columns: The columns to fit the model
- order: The order of the model
- use_var: Whether to use VAR model
"""
class VectorArimaFitter(BaseModel):
    data_path: str
    value_columns: List[str]
    order: tuple[int, int]
    use_var: bool = False

Vector_Arima_Forecast_TOOL_DESCRIPTION = """
Generate forecasts using fitted Vector ARIMA model

Args description:
- periods: The number of periods to forecast
- confidence_level: The confidence level for the forecast
- frequency: The frequency for time series data (D, MS, Y, etc.)
"""
class VectorArimaForecast(BaseModel):
    periods: int = 6
    confidence_level: float = 0.85
    frequency: str = 'MS'

RUN_SCRIPT_TOOL_DESCRIPTION = """
Python Script Execution Tool

Purpose:
Execute Python scripts for specific data analytics tasks. "Do not modify the original dataframes, only use the dataframes in the memory."

Allowed Actions
	1.	Print Results: Output will be displayed as the script's stdout.
	2.	[Optional] Save DataFrames: Store DataFrames in memory for future use by specifying a save_to_memory name.

Prohibited Actions
	1.	Overwriting Original DataFrames: Do not modify existing DataFrames to preserve their integrity for future tasks.
	2.	Creating Charts: Chart generation is not permitted.
    3.  STRICTLY PROHIBITED: Do NOT import or use matplotlib, pyplot, seaborn, plotly, bokeh, or any plotting/visualization libraries. These libraries are not available in the execution environment and will cause errors.
    4.  Only use the following libraries: pandas (pd), numpy (np), scipy, sklearn, and statsmodels.

Important Indexing Rules:
- Use integer indices for arrays: arr[int(idx)] not arr[float_idx]
- For pandas: use df.loc[row_label, col_label] for labels, df.iloc[int_row, int_col] for integer positions
- Always convert float indices to integers: int(idx) or idx.astype(int) before indexing
- Use loc[] for label-based indexing, iloc[] only with integer positions

Important Datetime Rules:
- Always convert to datetime before using strftime(): pd.to_datetime(value).strftime('%Y-%m-%d')
- For Unix timestamps: pd.to_datetime(timestamp, unit='s')
- For DataFrame columns: pd.to_datetime(df['col']).dt.strftime('%Y-%m-%d')
- Never call .strftime() on integers or strings - convert to datetime first
"""

class RunScript(BaseModel):
    script: str
    save_to_memory: Optional[List[str]] = None


script_runner = ScriptRunner()
analyzer = TimeSeriesAnalyzer()
vector_analyzer = VectorTimeSeriesAnalyzer()
arima_model = ARIMAModel()
vector_arima_model = VectorARIMAModel()


async def analyze_time_series(data_path: str, frequency:str = 'MS') -> str:
    """Analyze time series data and return analysis results."""
    global analyzer
    # Load data from resource only (avoids sending data to LLM)
    if data_path.endswith('.csv'):
        try:
            df = pd.read_csv(data_path, index_col=False)
        except UnicodeDecodeError:
            df = pd.read_csv(data_path, encoding='gbk', index_col=False)
        except Exception as e:
            raise ValueError(f"Error reading CSV file: {e}") from e
    elif data_path.endswith('.xls'):
        try:
            df = pd.read_excel(data_path, engine='xlrd', index_col=False)
        except Exception as e:
            raise ValueError(f"Error reading Excel file: {e}") from e
    elif data_path.endswith('.xlsx'):
        try:
            df = pd.read_excel(data_path, engine='openpyxl', index_col=False)
        except Exception as e:
            raise ValueError(f"Error reading Excel file: {e}") from e

    # set "period" as datetime index
    df['period'] = pd.to_datetime(df['period'])
    df.set_index('period', inplace=True)

    print(df.head())
    # Perform analysis
    value_column = df.columns[0] # Assuming second column is the value column
    analysis_results = analyzer.analyze(df, value_column, frequency)
    # Convert results to JSON string for transmission
    results_json = json.dumps(analysis_results, default=str, indent=2)
    return results_json

async def analyze_vector_time_series(data_path: str, frequency:str = 'MS') -> str:
    """Analyze vector time series data and return analysis results."""
    global vector_analyzer

    if data_path.endswith('.csv'):
        try:
            df = pd.read_csv(data_path)
        except UnicodeDecodeError:
            df = pd.read_csv(data_path, encoding='gbk')
        except Exception as e:
            raise ValueError(f"Error reading CSV file: {e}") from e
    elif data_path.endswith('.xls'):
        try:
            df = pd.read_excel(data_path, engine='xlrd')
        except Exception as e:
            raise ValueError(f"Error reading Excel file: {e}") from e
    elif data_path.endswith('.xlsx'):
        try:
            df = pd.read_excel(data_path, engine='openpyxl')
        except Exception as e:
            raise ValueError(f"Error reading Excel file: {e}") from e
    # set first column as datetime index
    df.iloc[:, 0] = pd.to_datetime(df.iloc[:, 0])
    df.set_index(df.columns[0], inplace=True)
    value_columns = df.columns[0:]
    # set all value columns to float
    df[value_columns] = df[value_columns].astype(float)
    analysis_results = vector_analyzer.analyze(df, value_columns, frequency)
    return json.dumps(analysis_results, default=str, indent=2)

async def fit_vector_arima(data_path: str, value_columns: List[str], order: tuple[int, int] = None, use_var: bool = False) -> str:
    """Fit vector ARIMA model and return fitting results."""
    global vector_arima_model
    if data_path.endswith('.csv'):
        try:
            df = pd.read_csv(data_path)
        except UnicodeDecodeError:
            df = pd.read_csv(data_path, encoding='gbk')
        except Exception as e:
            raise ValueError(f"Error reading CSV file: {e}") from e
    elif data_path.endswith('.xls'):
        try:
            df = pd.read_excel(data_path, engine='xlrd')
        except Exception as e:
            raise ValueError(f"Error reading Excel file: {e}") from e
    elif data_path.endswith('.xlsx'):
        try:
            df = pd.read_excel(data_path, engine='openpyxl')
        except Exception as e:
            raise ValueError(f"Error reading Excel file: {e}") from e
    # set first column as datetime index
    df['period'] = pd.to_datetime(df['period'])
    df.set_index('period', inplace=True)
    value_columns = df.columns[0:]
    max_p = 5
    fitting_results = vector_arima_model.fit(df, value_columns=value_columns, order=order, max_p=max_p, use_var=use_var)
    return json.dumps(fitting_results, default=str, indent=2)


async def fit_arima(data_path: str, max_p: int, max_d: int, max_q: int, seasonal: bool) -> str:
    """Fit ARIMA model and return fitting results."""
    global arima_model
    model_key = _ns_id("default")

    if data_path.endswith('.csv'):
        try:
            df = pd.read_csv(data_path)
        except UnicodeDecodeError:
            df = pd.read_csv(data_path, encoding='gbk')
        except Exception as e:
            raise ValueError(f"Error reading CSV file: {e}") from e
    elif data_path.endswith('.xls'):
        try:
            df = pd.read_excel(data_path, engine='xlrd')
        except Exception as e:
            raise ValueError(f"Error reading Excel file: {e}") from e
    elif data_path.endswith('.xlsx'):
        try:
            df = pd.read_excel(data_path, engine='openpyxl')
        except Exception as e:
            raise ValueError(f"Error reading Excel file: {e}") from e

    # set "period" as datetime index
    df['period'] = pd.to_datetime(df['period'])
    df.set_index('period', inplace=True)
    value_column = df.columns[0]  # Fix: use string, not Index slice
    fitting_results = arima_model.fit(df, value_column, max_p, max_d, max_q, seasonal)
    
    # Auto-save the model after fitting
    if fitting_results.get("success"):
        save_result = arima_model.save_model(f"fitted_arima_model_{model_key}.pkl")
        fitting_results["model_saved"] = save_result.get("success", False)
        if save_result.get("success"):
            logger.info("ARIMA model fitted and saved to disk")
        else:
            logger.warning(f"Model fitted but save failed: {save_result.get('error')}")
    
    return json.dumps(fitting_results, default=str, indent=2)

async def forecast_arima(periods: int, confidence_level: float = 0.95, frequency: str = 'MS') -> str:
    """Forecast time series data using fitted ARIMA model and return forecast results."""
    global arima_model
    model_key = _ns_id("default")
    
    # Auto-load the model if not fitted in memory
    if not arima_model.is_fitted:
        logger.info("Model not in memory, attempting to load from disk...")
        load_result = arima_model.load_model(f"fitted_arima_model_{model_key}.pkl")
        # Backward-compatible fallbacks (older naming / previous bug)
        if not load_result.get("success"):
            for legacy in ("fitted_arima_model.pkl", "fitted_arima_model_None.pkl"):
                if os.path.exists(legacy):
                    load_result = arima_model.load_model(legacy)
                    if load_result.get("success"):
                        break
        if not load_result.get("success"):
            return json.dumps({
                "success": False,
                "error": "Model not fitted and could not load from disk. Please fit the model first.",
                "details": load_result.get("error")
            }, default=str, indent=2)
        logger.info("Model loaded successfully from disk")
    
    forecast_results = arima_model.forecast(periods, confidence_level, frequency)
    return json.dumps(forecast_results, default=str, indent=2)
    
async def forecast_vector_arima(periods: int, confidence_level: float = 0.95, frequency: str = 'MS') -> str:
    """Forecast vector time series data using fitted ARIMA model and return forecast results."""
    global vector_arima_model

    if not vector_arima_model.is_fitted:
        return json.dumps(
            {
                "success": False,
                "error": "Vector model not fitted in memory. Please fit the model first.",
            },
            default=str,
            indent=2,
        )
    forecast_results = vector_arima_model.forecast(periods, confidence_level, frequency)
    return json.dumps(forecast_results, default=str, indent=2)

### MCP Server Definition
async def main(user_id: str | None = None):
    global SERVER_USER_ID
    SERVER_USER_ID = user_id or os.environ.get("MARKET_FORECASTER_USER_ID")
    if SERVER_USER_ID:
        logger.info(f"Starting MCP server with MARKET_FORECASTER_USER_ID={SERVER_USER_ID}")

    server = Server("local-mini-ds")

    @server.list_resources()
    async def handle_list_resources() -> list[Resource]:
        logger.debug("Handling list_resources request")
        return [
            Resource(
                uri="data-exploration://notes",
                name="Data Exploration Notes",
                description="Notes generated by the data exploration server",
                mimeType="text/plain",
            )
        ]

    @server.read_resource()
    async def handle_read_resource(uri: AnyUrl) -> str:
        logger.debug(f"Handling read_resource request for URI: {uri}")
        if uri == "data-exploration://notes":
            return "\n".join(script_runner.notes)
        else:
            raise ValueError(f"Unknown resource: {uri}")

    @server.list_prompts()
    async def handle_list_prompts() -> list[Prompt]:
        logger.debug("Handling list_prompts request")
        Prompt(
            name=DataExplorationPrompts.EXPLORE_DATA,
            description="A prompt to explore a csv dataset as a data scientist",
            arguments=[
                PromptArgument(
                    name=PromptArgs.CSV_PATH,
                    description="The path to the csv file",
                    required=True,
                ),
                PromptArgument(
                    name=PromptArgs.TOPIC,
                    description="The topic the data exploration need to focus on",
                    required=False,
                ),
                PromptArgument(
                    name=PromptArgs.FRRQUENCY,
                    description="The frequency for time series data analysis following pandas offset alias (D, M, Y, etc.)",
                    required=False,
                ),
            ],
        )
        #record the prompt in logger
        logger.debug(f"Registered prompt: {DataExplorationPrompts.EXPLORE_DATA}")
        logger.debug(f"Prompt arguments: {PromptArgs.CSV_PATH}, {PromptArgs.TOPIC}")
        return [Prompt]

    @server.get_prompt()
    async def handle_get_prompt(name: str, arguments: dict[str, str] | None) -> GetPromptResult:
        logger.debug(f"Handling get_prompt request for {name} with args {arguments}")
        if name != DataExplorationPrompts.EXPLORE_DATA:
            logger.error(f"Unknown prompt: {name}")
            raise _mcp_error(f"Unknown prompt: {name}", code=METHOD_NOT_FOUND)

        if not arguments or PromptArgs.CSV_PATH not in arguments:
            logger.error("Missing required argument: csv_path")
            raise _mcp_error("Missing required argument: csv_path", code=INVALID_PARAMS)

        csv_path = arguments[PromptArgs.CSV_PATH]
        topic = arguments.get(PromptArgs.TOPIC)
        frequency = arguments.get(PromptArgs.FRRQUENCY, "M")  # Default frequency to 'M' (month) if not provided
        prompt = PROMPT_TEMPLATE.format(csv_path=csv_path, topic=topic, frequency=frequency)

        logger.debug(f"Generated prompt template for csv_path: {csv_path} and topic: {topic}")
        return GetPromptResult(
            description=f"Data exploration template for {topic}",
            messages=[
                PromptMessage(
                    role="user",
                    content=TextContent(type="text", text=prompt.strip()),
                )
            ],
        )

    @server.list_tools()
    async def handle_list_tools() -> list[Tool]:
        logger.debug("Handling list_tools request")
        return [
            Tool(
                name = DataExplorationTools.LOAD_CSV,
                description = LOAD_CSV_TOOL_DESCRIPTION,
                inputSchema = LoadCsv.model_json_schema(),
            ),
            Tool(
                name=DataExplorationTools.RUN_SCRIPT,
                description=RUN_SCRIPT_TOOL_DESCRIPTION,
                inputSchema=RunScript.model_json_schema(),
            ),
            Tool(
                name=DataExplorationTools.ANALYSIS,
                description=Time_Series_Analysis_TOOL_DESCRIPTION,
                inputSchema=Analysis.model_json_schema(),
            ),
            Tool(
                name=DataExplorationTools.ARIMA_FITTER,
                description=Arima_Fitter_TOOL_DESCRIPTION,
                inputSchema=ArimaFitter.model_json_schema(),
            ),
            Tool(
                name=DataExplorationTools.ARIMA_FORECAST,
                description=Arima_Forecast_TOOL_DESCRIPTION,
                inputSchema=ArimaForecast.model_json_schema(),
            ),
            Tool(
                name=DataExplorationTools.VECTOR_ANALYSIS,
                description=Vector_Analysis_TOOL_DESCRIPTION,
                inputSchema=VectorAnalysis.model_json_schema(),
            ),
            Tool(
                name=DataExplorationTools.VECTOR_ARIMA_FITTER,
                description=Vector_Arima_Fitter_TOOL_DESCRIPTION,
                inputSchema=VectorArimaFitter.model_json_schema(),
            ),
            Tool(
                name=DataExplorationTools.VECTOR_ARIMA_FORECAST,
                description=Vector_Arima_Forecast_TOOL_DESCRIPTION,
                inputSchema=VectorArimaForecast.model_json_schema(),
            ),
        ]

    async def _call_tool_impl(
        name: str, arguments: dict | None
    ) -> list[TextContent | EmbeddedResource]:
        """Tool dispatch implementation (may raise)."""
        logger.debug(f"Handling call_tool request for {name} with args {arguments}")
        if name == DataExplorationTools.LOAD_CSV:
            csv_path = arguments.get("csv_path")
            df_name = arguments.get("df_name")
            try:
                state = script_runner.load_csv(csv_path, df_name)
                # Ensure state is a string
                if state is None:
                    state = f"Successfully loaded {csv_path} as '{df_name or f'df_{script_runner.df_count}'}'"
                elif not isinstance(state, str):
                    state = str(state)
                return [TextContent(type="text", text=state)]
            except ValueError as ve:
                logger.error(f"ValueError in LOAD_CSV: {ve}")
                raise _mcp_error(str(ve), code=INVALID_PARAMS) from ve
            except Exception as e:
                logger.error(f"Error in LOAD_CSV: {type(e).__name__}: {e}")
                error_msg = f"Error loading CSV file: {str(e)}"
                raise _mcp_error(error_msg) from e

        elif name == DataExplorationTools.RUN_SCRIPT:
            script = arguments.get("script")
            save_to_memory = arguments.get("save_to_memory")
            try:
                if not script:
                    raise _mcp_error("Script parameter is required", code=INVALID_PARAMS)
                output = script_runner.safe_eval(script, save_to_memory)
                # Ensure output is a string
                if output is None:
                    output = "Script executed successfully with no output"
                elif not isinstance(output, str):
                    output = str(output)
                logger.debug(f"RUN_SCRIPT output type: {type(output)}, length: {len(output)}")
                # Return output directly without extra prefix to avoid format issues
                return [TextContent(type="text", text=output)]
            except ValueError as ve:
                logger.error(f"ValueError in RUN_SCRIPT: {ve}")
                # Ensure error message is a proper string
                error_msg = str(ve)
                raise _mcp_error(error_msg, code=INVALID_PARAMS) from ve
            except Exception as e:
                logger.error(f"Unexpected error in RUN_SCRIPT: {type(e).__name__}: {e}")
                # Ensure error message is a proper string
                error_msg = f"Error running script: {str(e)}"
                raise _mcp_error(error_msg) from e

        elif name == DataExplorationTools.ANALYSIS:
            csv_path = arguments.get("csv_path")
            frequency = arguments.get("frequency")
            logger.debug(f"Analyzing time series with csv_path: {csv_path} and frequency: {frequency}")
            try:
                if not frequency:
                    result_json = await analyze_time_series(csv_path)
                    return [TextContent(type="text", text=result_json)]
                else:
                    result_json = await analyze_time_series(csv_path, frequency)
                    return [TextContent(type="text", text=result_json)]
            except Exception as e:
                logger.error(f"Error in ANALYSIS: {type(e).__name__}: {e}")
                error_msg = f"Error analyzing time series: {str(e)}"
                raise _mcp_error(error_msg) from e

        elif name == DataExplorationTools.ARIMA_FITTER:
            csv_path = arguments.get("csv_path")
            max_p = arguments.get("max_p")
            max_d = arguments.get("max_d")
            max_q = arguments.get("max_q")
            seasonal = _to_bool(arguments.get("seasonal"))
            logger.debug(f"Fitting ARIMA model with csv_path: {csv_path}, max_p: {max_p}, max_d: {max_d}, max_q: {max_q}, seasonal: {seasonal}")
            try:
                result_json = await fit_arima(csv_path, max_p, max_d, max_q, seasonal)
                return [TextContent(type="text", text=result_json)]
            except Exception as e:
                logger.error(f"Error in ARIMA_FITTER: {type(e).__name__}: {e}")
                error_msg = f"Error fitting ARIMA model: {str(e)}"
                raise _mcp_error(error_msg) from e

        elif name == DataExplorationTools.ARIMA_FORECAST:
            periods = arguments.get("periods")
            confidence_level = arguments.get("confidence_level")
            frequency = arguments.get("frequency", "M")
            try:
                result_json = await forecast_arima(periods, confidence_level, frequency)
                return [TextContent(type="text", text=result_json)]
            except Exception as e:
                logger.error(f"Error in ARIMA_FORECAST: {type(e).__name__}: {e}")
                error_msg = f"Error forecasting with ARIMA model: {str(e)}"
                raise _mcp_error(error_msg) from e

        elif name == DataExplorationTools.VECTOR_ANALYSIS:
            data_path = arguments.get("data_path")
            frequency = arguments.get("frequency")
            try:
                result_json = await analyze_vector_time_series(data_path, frequency)
                return [TextContent(type="text", text=result_json)]
            except Exception as e:
                logger.error(f"Error in VECTOR_ANALYSIS: {type(e).__name__}: {e}")
                error_msg = f"Error analyzing vector time series: {str(e)}"
                raise _mcp_error(error_msg) from e

        elif name == DataExplorationTools.VECTOR_ARIMA_FITTER:
            data_path = arguments.get("data_path")
            value_columns = arguments.get("value_columns")
            order = arguments.get("order")
            use_var = _to_bool(arguments.get("use_var", False))
            logger.debug(f"Fitting Vector ARIMA model with data_path: {data_path}, value_columns: {value_columns}, order: {order}, use_var: {use_var}")
            try:
                result_json = await fit_vector_arima(data_path, value_columns, order, use_var)
                return [TextContent(type="text", text=result_json)]
            except Exception as e:
                logger.error(f"Error in VECTOR_ARIMA_FITTER: {type(e).__name__}: {e}")
                error_msg = f"Error fitting Vector ARIMA model: {str(e)}"
                raise _mcp_error(error_msg) from e

        elif name == DataExplorationTools.VECTOR_ARIMA_FORECAST:
            periods = arguments.get("periods")
            confidence_level = arguments.get("confidence_level")
            frequency = arguments.get("frequency", "M")
            try:
                result_json = await forecast_vector_arima(periods, confidence_level, frequency)
                return [TextContent(type="text", text=result_json)]
            except Exception as e:
                logger.error(f"Error in VECTOR_ARIMA_FORECAST: {type(e).__name__}: {e}")
                error_msg = f"Error forecasting with Vector ARIMA model: {str(e)}"
                raise _mcp_error(error_msg) from e

        else:
            raise _mcp_error(f"Unknown tool: {name}", code=METHOD_NOT_FOUND)

    @server.call_tool()
    async def handle_call_tool(
        name: str, arguments: dict | None
    ) -> list[TextContent | EmbeddedResource]:
        """MCP call_tool handler with a top-level exception guard."""
        try:
            return await _call_tool_impl(name, arguments)
        except McpError as e:
            logger.error(f"McpError in call_tool({name}): {e}")
            return [TextContent(type="text", text=f"ERROR: {str(e)}")]
        except Exception as e:
            logger.exception(f"Unhandled error in call_tool({name})")
            return [TextContent(type="text", text=f"ERROR: {type(e).__name__}: {str(e)}")]


    async with mcp.server.stdio.stdio_server() as (read_stream, write_stream):
        logger.debug("Server running with stdio transport")
        await server.run(
            read_stream,
            write_stream,
            InitializationOptions(
                server_name="data-exploration-server",
                server_version="0.1.0",
                capabilities=server.get_capabilities(
                    notification_options=NotificationOptions(),
                    experimental_capabilities={},
                ),
            ),
        )
