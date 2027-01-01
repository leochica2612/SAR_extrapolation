import pandas as pd
import numpy as np
from openpyxl.styles import Alignment, Font, PatternFill, Border, Side
from openpyxl.utils import get_column_letter
from openpyxl import load_workbook
from openpyxl.formatting.rule import ColorScaleRule
from copy import copy
from TFM_utils.data_retrieve import Data_Retrieved
from io import BytesIO
import matplotlib.pyplot as plt
from openpyxl.drawing.image import Image as XLImage

def export_results_to_excel(
    all_data: Data_Retrieved,
    output_path="TFM_results.xlsx",
    stability_by_file=None,
    avoid_for_metrics = None
):
    """
    Export retrieved wind and atmospheric data to Excel.

    Parameters
    ----------
    all_data : Data_Retrieved
        Container holding the results for each processed file.
    output_path : str
        Destination Excel filename.
    stability_by_file : dict, optional
        Mapping from filename to stability label, e.g.:
        {"file_1": "vvu", "file_2": "u"}.
    """

    stability_by_file = stability_by_file or {}

    map_rows = []
    wind_rows = []
    angle_rows = []
    atmospheric_rows = []
    real_wind_rows = []
    sigma_rows = []
    
    relerr_rows = []
    abserr_rows = []
    errors_by_level = {}
    
    fin_relerr_rows = []
    fin_abserr_rows = []
    fin_errors_by_level = {}
    
    neutral_relerr_rows = []
    neutral_abserr_rows = []
    neutral_errors_by_level = {}

    for filename, values in all_data.results.items():

        # --------------------------------------------------
        # Sheet 1: map
        # --------------------------------------------------
        map_rows.append({
            "MAP NUMBER": values.map_number,
            "FILENAME": filename,
        })

        # --------------------------------------------------
        # Sheet 2: Real Wind Speed
        # --------------------------------------------------
        if len(values.wind_real) == 0:
            continue
        real_wind_row = {
            "MAP NUMBER": values.map_number,
        }
        for height, wind in zip(values.heights, values.wind_real):
            real_wind_row[f"Height [{height} m]"] = wind

        real_wind_rows.append(real_wind_row)
        
        # --------------------------------------------------
        # Sheet: Angles
        # --------------------------------------------------
        angle_row = {
            "MAP NUMBER": values.map_number,
            "WIND DIRECTION FROM [deg]": values.wind_direction_from,
            "WIND DIRECTION TO [deg]": values.wind_direction_to,  
            "PLATFORM HEADING [deg]": values.platform_heading,
            "PLATFORM AZIMUTH [deg]": values.platform_azimuth,
            "RIGHT LOOKING [deg]": values.right_looking,
            "LOOK ESTIMATED [deg]": values.look_estimated,
            "LOOK PREDICTED [deg]": values.look_predicted,
            "CHECK PLATFORM [deg]": values.check_platform,
            "PHI RELATIVE [deg]": values.phi_relative,
        }
        angle_rows.append(angle_row)
        
        # --------------------------------------------------
        # Sheet 3: Wind data retrieved
        # --------------------------------------------------
        wind_row = {
            "MAP NUMBER": values.map_number,
            "ROW DB": values.row_db,
            "L REAL [m]": values.L_real,
            "REAL WIND [lowest altitude m]": values.wind_real[0],
            "REAL WIND EXTRAPOLATED [10m]": values.wind_new_value_10m,
            "REAL WIND EXTRAPOLATED NEUTRAL [10m]": values.wind_new_value_10m_neutral,
        }
        len_wind_row = len(wind_row)
        # --------------------------------------------------
        # Sheet 4: Atmospheric data
        # --------------------------------------------------
        atmospheric_rows.append({
            "MAP NUMBER": values.map_number,
            "ROW DB": values.row_db,
            "STABILITY": values.stability,
            "L REAL [m]": values.L_real,
            "L RETRIEVED [m]": values.L_retrieved,
            "U* RETRIEVED [m/s]": values.u_star_retrieved,
            "U* NEUTRAL [m/s]": values.u_star_neutral,
        })
        # --------------------------------------------------
        # Sheet 5: Stadistics Wind data
        # --------------------------------------------------
        abserr_row = {
            "MAP NUMBER": values.map_number,
        }
        relerr_row = {
            "MAP NUMBER": values.map_number,
        }
        # --------------------------------------------------
        # Sheet 6: Final Stadistics Wind data
        # --------------------------------------------------
        fin_abserr_row = {
            "MAP NUMBER": values.map_number,
        }
        fin_relerr_row = {
            "MAP NUMBER": values.map_number,
        }
        # --------------------------------------------------
        # Sheet 7: Neutral Stadistics Wind data
        # --------------------------------------------------
        neutral_abserr_row = {
            "MAP NUMBER": values.map_number,
        }
        neutral_relerr_row = {
            "MAP NUMBER": values.map_number,
        }
        # --------------------------------------------------
        # Sheet 8: Sigma Analysis
        # --------------------------------------------------

        sigma_expected = values.sigma_expected
        sigma_mean = values.sigma_sars_mean

        # Default values
        sigma_p25 = values.sigma_vv_p25
        sigma_p75 = values.sigma_vv_p75
        absolute_error = np.nan
        relative_error = np.nan
        flag = False
        message = ""

        # Calculate errors
        if sigma_expected is not None and sigma_mean is not None:
            absolute_error = abs(sigma_expected - sigma_mean)
            if sigma_mean != 0:
                relative_error = absolute_error / abs(sigma_mean)

        # Calculate percentiles from SAR sigma distribution
        if sigma_expected is not None and sigma_p75 is not None and sigma_p25 is not None:
            if sigma_expected > sigma_p75:
                flag = True
                message = ("This tile can apparently be solved using the GMF S1IW.")

            elif sigma_expected < sigma_p25:
                flag = True
                message = ("Too much noise, a better filtering is needed.")

        sigma_rows.append({
            "MAP NUMBER": values.map_number,
            "SIGMA EXPECTED": sigma_expected,
            "SIGMA SARS MEAN": sigma_mean,
            "ABSOLUTE ERROR": absolute_error,
            "RELATIVE ERROR": relative_error,
            "SIGMA P25": sigma_p25,
            "SIGMA P75": sigma_p75,
            "FLAG": flag,
            "MESSAGE": message,
        })

        # Retrieved wind for each level
        len_levels = 0
        if values.wind_retrieved_10m is not None:
            for level, wind in values.wind_retrieved_10m.items():
                #----------------------------------------------
                wind_real = values.wind_real[0] # First value of the wind array at the lowest heigth
                final_wind = values.wind_new_value_10m
                neutral_wind = values.wind_new_value_10m_neutral
                #----------------------------------------------
                error = wind - wind_real # Wind real at certain heigth
                final_error = wind- final_wind # Wind extrapolated at 10m
                neutral_error = wind - neutral_wind
                #----------------------------------------------
                wind_row[f"Level [{level}]"] = wind
                #----------------------------------------------
                abserr_row[f"{level}"] = error
                relerr_row[f"{level}"] = abs(error / wind_real)
                #----------------------------------------------
                fin_abserr_row[f"{level}"] = final_error
                fin_relerr_row[f"{level}"] = abs(final_error / final_wind)
                #----------------------------------------------
                neutral_abserr_row[f"{level}"] = neutral_error
                neutral_relerr_row[f"{level}"] = abs(neutral_error / neutral_wind)
                #----------------------------------------------
                len_levels += 1
                if values.map_number in avoid_for_metrics:
                    continue
                errors_by_level.setdefault(level, []).append(error)
                fin_errors_by_level.setdefault(level, []).append(final_error)
                neutral_errors_by_level.setdefault(level, []).append(neutral_error)
                
        wind_rows.append(wind_row)
        abserr_rows.append(abserr_row)
        relerr_rows.append(relerr_row)
        
        fin_abserr_rows.append(fin_abserr_row)
        fin_relerr_rows.append(fin_relerr_row)
        
        neutral_abserr_rows.append(neutral_abserr_row)
        neutral_relerr_rows.append(neutral_relerr_row)
    
    metrics_by_level = {}
    for level, errors in errors_by_level.items():
        metrics_by_level[level] = {
            "MAE": np.mean(np.abs(errors)),
            "RMSE": np.sqrt(np.mean(np.square(errors))),
            "BIAS": np.mean(errors),
        }
        
    final_metrics_by_level = {}
    for level, errors in fin_errors_by_level.items():
        final_metrics_by_level[level] = {
            "MAE": np.mean(np.abs(errors)),
            "RMSE": np.sqrt(np.mean(np.square(errors))),
            "BIAS": np.mean(errors),
        }
        
    neutral_metrics_by_level = {}
    for level, errors in neutral_errors_by_level.items():
        neutral_metrics_by_level[level] = {
            "MAE": np.mean(np.abs(errors)),
            "RMSE": np.sqrt(np.mean(np.square(errors))),
            "BIAS": np.mean(errors),
        }
    
    # Build dataframes
    map_df = pd.DataFrame(map_rows, columns=["MAP NUMBER", "FILENAME"])
    real_wind_df = pd.DataFrame(real_wind_rows)
    angles_df = pd.DataFrame(angle_rows)
    wind_df = pd.DataFrame(wind_rows)
    atmospheric_df = pd.DataFrame(atmospheric_rows)
    # --------------------------------------------
    abserr_df = pd.DataFrame(abserr_rows)
    relerr_df = pd.DataFrame(relerr_rows)
    metrics_df = pd.DataFrame(metrics_by_level)
    metrics_df.index.name = "MAP NUMBER"
    metrics_df = metrics_df.reset_index()
    abserr_df.columns = abserr_df.columns.map(str)
    relerr_df.columns = relerr_df.columns.map(str)
    metrics_df.columns = metrics_df.columns.map(str)
    metrics_df = metrics_df.rename(columns={"index": "MAP NUMBER"})
    empty_rows = pd.DataFrame([{},{}])
    stadistics_wind_df = pd.concat([abserr_df, empty_rows, relerr_df, empty_rows, metrics_df], ignore_index=True, sort=False)
    # ------------------------------------------
    fin_abserr_df = pd.DataFrame(fin_abserr_rows)
    fin_relerr_df = pd.DataFrame(fin_relerr_rows)
    fin_metrics_df = pd.DataFrame(final_metrics_by_level)
    fin_metrics_df.index.name = "MAP NUMBER"
    fin_metrics_df = fin_metrics_df.reset_index()
    fin_abserr_df.columns = fin_abserr_df.columns.map(str)
    fin_relerr_df.columns = fin_relerr_df.columns.map(str)
    fin_metrics_df.columns = fin_metrics_df.columns.map(str)
    fin_metrics_df = fin_metrics_df.rename(columns={"index": "MAP NUMBER"})
    fin_stadistics_wind_df = pd.concat([fin_abserr_df, empty_rows, fin_relerr_df, empty_rows, fin_metrics_df], ignore_index=True, sort=False)
    # ------------------------------------------
    neutral_abserr_df = pd.DataFrame(neutral_abserr_rows)
    neutral_relerr_df = pd.DataFrame(neutral_relerr_rows)
    neutral_metrics_df = pd.DataFrame(neutral_metrics_by_level)
    neutral_metrics_df.index.name = "MAP NUMBER"
    neutral_metrics_df = neutral_metrics_df.reset_index()
    neutral_abserr_df.columns = neutral_abserr_df.columns.map(str)
    neutral_relerr_df.columns = neutral_relerr_df.columns.map(str)
    neutral_metrics_df.columns = neutral_metrics_df.columns.map(str)
    neutral_metrics_df = neutral_metrics_df.rename(columns={"index": "MAP NUMBER"})
    neutral_stadistics_wind_df = pd.concat([neutral_abserr_df, empty_rows, neutral_relerr_df, empty_rows, neutral_metrics_df], ignore_index=True, sort=False)
    #-------------------------------------------
    sigma_df = pd.DataFrame(sigma_rows)
    
    # --------------------------------------------------
    # Wind Figures
    # --------------------------------------------------

    # Find available Level columns
    level_columns = [col for col in wind_df.columns if str(col).startswith("Level [")]

    if not level_columns:
        raise ValueError("No Level columns available in Wind retrieved.")

    # Prefer Level [49], otherwise use the last available level
    selected_level = (
        "Level [49]" if "Level [49]" in level_columns
        else level_columns[-1]
    )

    print(f"Wind figures using: {selected_level}")

    # Prepare data for both figures
    plot_data = [
        (
            "REAL WIND EXTRAPOLATED [10m]",
            selected_level,
            "Wind extrapolated at 10m",
            "Wind retrieved at selected level"
        ),
        (
            "REAL WIND EXTRAPOLATED NEUTRAL [10m]",
            selected_level,
            "Neutral wind extrapolated at 10m",
            "Wind retrieved at selected level"
        )
    ]

    # Store figures in memory
    figure_buffers = []

    for x_col, y_col, xlabel, ylabel in plot_data:

        # Select columns and remove missing values
        plot_df = wind_df[[x_col, y_col]].copy()
        plot_df[x_col] = pd.to_numeric(plot_df[x_col], errors="coerce")
        plot_df[y_col] = pd.to_numeric(plot_df[y_col], errors="coerce")
        plot_df = plot_df.dropna()

        # Create figure
        fig, ax = plt.subplots(figsize=(8, 6))
        x = plot_df[x_col].values
        y = plot_df[y_col].values
        ax.scatter(x, y, alpha=0.7, edgecolors="black", s=35)

        # Reference line y = x
        if not plot_df.empty:
            min_val = min(plot_df[x_col].min(), plot_df[y_col].min())
            max_val = max(plot_df[x_col].max(), plot_df[y_col].max())
            ax.plot([min_val, max_val], [min_val, max_val], "r--", label="y = x")
        
        # Calculate RMSE and R²
        rmse = np.sqrt(np.mean((y - x)**2))
        ss_res = np.sum((y - x)**2)
        ss_tot = np.sum((y - np.mean(y))**2)
        r2 = 1 - ss_res / ss_tot if ss_tot != 0 else np.nan

        ax.set_xlabel(xlabel + " [m/s]")
        ax.set_ylabel(ylabel + " [m/s]")
        ax.set_title(f"{x_col} vs {selected_level}")

        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper left")

        # RMSE and R² below legend
        metrics_text = (f"RMSE = {rmse:.3f} m/s\n $R^2$ = {r2:.3f}")
        ax.text(0.02, 0.82, metrics_text, transform=ax.transAxes, fontsize=10, verticalalignment="top",
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.85, edgecolor="gray"))
        fig.tight_layout()

        # Save figure in memory
        buffer = BytesIO()
        fig.savefig(buffer, format="png", dpi=300, bbox_inches="tight")
        buffer.seek(0)
        figure_buffers.append(buffer)
        plt.close(fig)

    # Export both sheets
    light_grey = PatternFill(fill_type="solid", fgColor="D9D9D9")
    thin_grey = Side(style="thin", color="808080")
    title_border = Border(left=thin_grey, right=thin_grey, top=thin_grey, bottom=thin_grey)
    title_alignment = Alignment(horizontal="center", vertical="center")
    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        # Map sheet
        map_df.to_excel(writer, sheet_name="map", index=False, startrow=1)
        ms = writer.sheets["map"]
        ms.merge_cells("A1:B1")
        ms["A1"] = "Map"
        ms["A1"].alignment = Alignment(horizontal="center", vertical="center")
        ms["A1"].fill = PatternFill(fill_type="solid", fgColor="D9EAF7")
        #Real wind
        real_wind_df.to_excel(writer, sheet_name="Real Wind", index=False)
        # Angle Sheet
        angles_df.to_excel(writer, sheet_name="Angles", index=False)
        # Wind sheet
        wind_df.to_excel(writer, sheet_name="Wind retrieved", index=False, startrow=1)
        ws = writer.sheets["Wind retrieved"]
        start_ws_1 = get_column_letter(len_wind_row)
        start_ws_2 = get_column_letter(len_wind_row+1)
        end_ws = get_column_letter(len_wind_row + len_levels + 1)
        ws.merge_cells(f"A1:{start_ws_1}1")
        ws.merge_cells(f"{start_ws_2}1:{end_ws}1")
        ws["A1"] = "Initial parameters"
        ws["A1"].alignment = Alignment(horizontal="center", vertical="center")
        ws[f"{start_ws_2}1"] = "Levels"
        ws[f"{start_ws_2}1"].alignment = Alignment(horizontal="center", vertical="center")
        
        atmospheric_df.to_excel(writer, sheet_name="Atmospheric retrieved", index=False, startrow=1)
        stadistics_wind_df.to_excel(writer, sheet_name="Statistics Wind", index=False, startrow=1)
        fin_stadistics_wind_df.to_excel(writer, sheet_name="Final Statistics Wind", index=False, startrow=1)
        sigma_df.to_excel(writer, sheet_name="Sigma Analysis", index=False)
        neutral_stadistics_wind_df.to_excel(writer, sheet_name="Neutral Statistics Wind", index=False, startrow=1)
        # Sheet: Wind Figures
        figures_ws = writer.book.create_sheet("Wind Figures")

        # Insert first figure
        img1 = XLImage(figure_buffers[0])
        img1.width = 650
        img1.height = 480
        figures_ws.add_image(img1, "A1")

        # Insert second figure
        img2 = XLImage(figure_buffers[1])
        img2.width = 650
        img2.height = 480
        figures_ws.add_image(img2, "L1")
        
        for sheet, ranges in [
            (ms, ["A1:B1"]),
            (ws, [f"A1:{start_ws_1}1", f"{start_ws_2}1:{end_ws}1"]),
        ]:
            for cell_range in ranges:
                for row in sheet[cell_range]:
                    for cell in row:
                        cell.fill = light_grey
                        cell.border = title_border
                        cell.alignment = title_alignment

        # Optional: title row height
        ms.row_dimensions[1].height = 25
        ws.row_dimensions[1].height = 25

    print(f"Excel file generated: {output_path}")


def postprocess_statistics_wind(
    output_path="TFM_results.xlsx",
    sheet_name="Statistics Wind",
):
    wb = load_workbook(output_path)

    if sheet_name not in wb.sheetnames:
        wb.close()
        raise ValueError(
            f"Sheet '{sheet_name}' not found in '{output_path}'."
        )

    ws = wb[sheet_name]
    target_metrics = {"MAE", "RMSE", "BIAS"}

    # Identify metric rows before inserting any new rows.
    metric_rows = []

    for row in range(1, ws.max_row + 1):
        value = ws.cell(row=row, column=1).value

        if isinstance(value, str):
            metric = value.strip().upper()

            if metric in target_metrics:
                metric_rows.append((row, metric))

    # Process from bottom to top so inserted rows do not
    # change the positions of metrics still to be processed.
    for row_number, metric in reversed(metric_rows):

        # Collect numeric cells, excluding column A.
        numeric_cells = [
            ws.cell(row=row_number, column=col)
            for col in range(2, ws.max_column + 1)
            if isinstance(
                ws.cell(row=row_number, column=col).value,
                (int, float),
            )
            and not isinstance(
                ws.cell(row=row_number, column=col).value,
                bool,
            )
        ]

        if not numeric_cells:
            continue

        # For BIAS, insert an auxiliary row containing
        # absolute values. Keep the original BIAS unchanged.
        if metric == "BIAS":
            aux_row = row_number + 1
            ws.insert_rows(aux_row)

            # Copy basic formatting from the original row.
            for col in range(1, ws.max_column + 1):
                source = ws.cell(row=row_number, column=col)
                target = ws.cell(row=aux_row, column=col)

                if source.has_style:
                    target._style = copy(source._style)

                if source.number_format:
                    target.number_format = source.number_format

                target.alignment = copy(source.alignment)
                target.protection = copy(source.protection)

                if source.hyperlink:
                    target._hyperlink = copy(source.hyperlink)

            ws.cell(aux_row, 1).value = "BIAS (ABS.)"

            for cell in numeric_cells:
                ws.cell(
                    row=aux_row,
                    column=cell.column,
                ).value = abs(cell.value)

            # Apply colors to the auxiliary row, not the
            # original BIAS row.
            cells_to_color = [
                ws.cell(row=aux_row, column=cell.column)
                for cell in numeric_cells
            ]

        else:
            # MAE and RMSE use their original values.
            cells_to_color = numeric_cells

        values = [cell.value for cell in cells_to_color]
        min_value = min(values)
        max_value = max(values)

        # If all values are equal, use a neutral color.
        if min_value == max_value:
            neutral_fill = PatternFill(
                fill_type="solid",
                fgColor="FFEB84",
            )

            for cell in cells_to_color:
                cell.fill = neutral_fill

            continue

        # Apply a green -> yellow -> red color scale.
        first_col = cells_to_color[0].column_letter
        last_col = cells_to_color[-1].column_letter
        color_row = cells_to_color[0].row

        color_rule = ColorScaleRule(
            start_type="num",
            start_value=min_value,
            start_color="63BE7B",  # Green: lowest error
            mid_type="num",
            mid_value=(min_value + max_value) / 2,
            mid_color="FFEB84",    # Yellow: intermediate
            end_type="num",
            end_value=max_value,
            end_color="F8696B",    # Red: highest error
        )

        ws.conditional_formatting.add(
            f"{first_col}{color_row}:{last_col}{color_row}",
            color_rule,
        )

    wb.save(output_path)
    wb.close()

    print(f"Statistics color formatting applied: {output_path}")