import math
import numpy as np


def remove_nan_wind(wind_speeds, heights, weights):
    for pos in range(len(wind_speeds) - 1, -1, -1):
        if math.isnan(wind_speeds[pos]):
            wind_speeds.pop(pos)
            heights.pop(pos)
            weights.pop(pos)

    return wind_speeds, heights, weights

def return_stability(L):
    if abs(L)>500:
        if L>500:
            L_bounds = [-3000, -500]
            stability = "u"
        else:
            L_bounds = [500, 3000]
            stability = "s"
    elif L<0:
        L_bounds = [-500,-0.01]
        stability = "u"
    elif L>0:
        L_bounds = [0.01,500]
        stability = "s"
    return stability, L_bounds

def return_conf_combination(db, file, opt):
    if opt == "CUP":
        wind_speeds = [
        float(db.db[db.db.filename==file].WSPD_CUP_34m.iloc[0]),
        float(db.db[db.db.filename==file].WSPD_CUP_41m.iloc[0]),
        float(db.db[db.db.filename==file].WSPD_CUP_51m.iloc[0]),
        float(db.db[db.db.filename==file].WSPD_CUP_61m.iloc[0]),
        float(db.db[db.db.filename==file].WSPD_CUP_71m.iloc[0]),
        float(db.db[db.db.filename==file].WSPD_CUP_91m.iloc[0]),
        float(db.db[db.db.filename==file].WSPD_CUP_102m.iloc[0]),
        ]
        heights = [34.0, 41.0, 51.0, 61.0, 71.0, 91.0, 102.0]
        weights = [1.0,  1.0,  1.0,  1.0,  1.0,  1.0,  1.0]
    elif opt == "MC":
        wind_speeds = [
        float(db.db[db.db.filename==file].WSPD_CUP_MC_41m.iloc[0]),
        float(db.db[db.db.filename==file].WSPD_CUP_MC_51m.iloc[0]),
        float(db.db[db.db.filename==file].WSPD_CUP_MC_61m.iloc[0]),
        float(db.db[db.db.filename==file].WSPD_CUP_MC_81m.iloc[0]),
        float(db.db[db.db.filename==file].WSPD_CUP_MC_102m.iloc[0])
        ]
        heights = [41.0, 51.0, 61.0, 81.0, 102.0]
        weights = [1.0,  1.0,  1.0,  1.0,  1.0]
    elif opt == "CUP_91":
        wind_speeds = [
        float(db.db[db.db.filename==file].WSPD_CUP_34m.iloc[0]),
        float(db.db[db.db.filename==file].WSPD_CUP_41m.iloc[0]),
        float(db.db[db.db.filename==file].WSPD_CUP_51m.iloc[0]),
        float(db.db[db.db.filename==file].WSPD_CUP_61m.iloc[0]),
        float(db.db[db.db.filename==file].WSPD_CUP_71m.iloc[0]),
        float(db.db[db.db.filename==file].WSPD_CUP_91m.iloc[0]),
        ]
        heights = [34.0, 41.0, 51.0, 61.0, 71.0, 91.0]
        weights = [1.0,  1.0,  1.0,  1.0,  1.0, 1.0]
    elif opt == "CUP_81":
        wind_speeds = [
        float(db.db[db.db.filename==file].WSPD_CUP_34m.iloc[0]),
        float(db.db[db.db.filename==file].WSPD_CUP_41m.iloc[0]),
        float(db.db[db.db.filename==file].WSPD_CUP_51m.iloc[0]),
        float(db.db[db.db.filename==file].WSPD_CUP_61m.iloc[0]),
        float(db.db[db.db.filename==file].WSPD_CUP_71m.iloc[0]),
        ]
        heights = [34.0, 41.0, 51.0, 61.0, 71.0]
        weights = [1.0,  1.0,  1.0,  1.0,  1.0]
    elif opt == "MC_81":
        wind_speeds = [
        float(db.db[db.db.filename==file].WSPD_CUP_MC_41m.iloc[0]),
        float(db.db[db.db.filename==file].WSPD_CUP_MC_51m.iloc[0]),
        float(db.db[db.db.filename==file].WSPD_CUP_MC_61m.iloc[0]),
        float(db.db[db.db.filename==file].WSPD_CUP_MC_81m.iloc[0]),
        ]
        heights = [41.0, 51.0, 61.0, 81.0]
        weights = [1.0,  1.0,  1.0,  1.0]
    elif opt == "MIX":
        wind_speeds = [
        float(db.db[db.db.filename==file].WSPD_CUP_34m.iloc[0]),
        float(db.db[db.db.filename==file].WSPD_CUP_MC_41m.iloc[0]),
        float(db.db[db.db.filename==file].WSPD_CUP_MC_51m.iloc[0]),
        float(db.db[db.db.filename==file].WSPD_CUP_MC_61m.iloc[0]),
        float(db.db[db.db.filename==file].WSPD_CUP_71m.iloc[0]),
        float(db.db[db.db.filename==file].WSPD_CUP_MC_81m.iloc[0]),
        float(db.db[db.db.filename==file].WSPD_CUP_91m.iloc[0]),
        float(db.db[db.db.filename==file].WSPD_CUP_MC_102m.iloc[0]),
        ]
        heights = [34.0, 41.0, 51.0, 61.0, 71.0, 81.0, 91.0, 102.0]
        weights = [0.8,  1.0,  1.0,  1.0,  0.8,  1.0,  0.8,  1.0]

    elif opt == "MIX_81":
        wind_speeds = [
        float(db.db[db.db.filename==file].WSPD_CUP_34m.iloc[0]),
        float(db.db[db.db.filename==file].WSPD_CUP_MC_41m.iloc[0]),
        float(db.db[db.db.filename==file].WSPD_CUP_MC_51m.iloc[0]),
        float(db.db[db.db.filename==file].WSPD_CUP_MC_61m.iloc[0]),
        float(db.db[db.db.filename==file].WSPD_CUP_71m.iloc[0]),
        float(db.db[db.db.filename==file].WSPD_CUP_MC_81m.iloc[0]),
        ]
        heights = [34.0, 41.0, 51.0, 61.0, 71.0, 81.0]
        weights = [0.8,  1.0,  1.0,  1.0,  0.8,  1.0]

    return wind_speeds, heights, weights


import numpy as np

def filter_wind_profiles(wind_speeds, heights, weights):
    wind_speeds = np.asarray(wind_speeds)
    heights = np.asarray(heights)
    weights = np.asarray(weights)

    n = len(wind_speeds)

    if n < 2:
        return wind_speeds, heights, weights

    # Longest Increasing Subsequence
    dp = [1] * n
    previous = [-1] * n

    for i in range(n):
        for j in range(i):
            if wind_speeds[j] < wind_speeds[i]:
                if dp[j] + 1 > dp[i]:
                    dp[i] = dp[j] + 1
                    previous[i] = j

    # Reconstruct the longest subsequence
    idx = int(np.argmax(dp))
    indices = []

    while idx != -1:
        indices.append(idx)
        idx = previous[idx]

    indices.reverse()
    indices = np.asarray(indices)

    return (
        wind_speeds[indices],
        heights[indices],
        weights[indices]
    )

