# Copied verbatim from the summit version; do not edit the algorithms here.
# Source: ics_mcsActor/1.10.14a/python/mcsActor/mcsRoutines/dbRoutinesMCS.py
import logging
import numpy as np
import pandas as pd


# --- ics_mcsActor/1.10.14a/python/mcsActor/mcsRoutines/dbRoutinesMCS.py:81-102
def writeTransformToDB(db, frameId, pfiTransform, cameraName, doCloseTransaction=False):
    """Write [x0,y0,theta,dscale,scale2,alpha_rot,camera_name] for one frame into mcs_pfi_transformation.

    The boresight the transform was applied about goes with them: it is recomputed from
    the altitude of every frame, so the parameters alone do not describe the transform
    that ran.

    If doCloseTransaction=True and a transaction is already active, commit here; else delegate to db.insert().
    """
    mcsDistortCols = ['x0', 'y0', 'theta', 'dscale', 'scale2']

    df = pd.DataFrame(pfiTransform.mcsDistort.getArgs().reshape(1, len(mcsDistortCols)), columns=mcsDistortCols)
    df['mcs_frame_id'] = frameId
    df['alpha_rot'] = float(pfiTransform.alphaRot)
    df['camera_name'] = cameraName
    df['mcs_boresight_x_pix'] = float(pfiTransform.mcs_boresight_x_pix)
    df['mcs_boresight_y_pix'] = float(pfiTransform.mcs_boresight_y_pix)

    db.insert_dataframe('mcs_pfi_transformation', df)

    return (df['mcs_frame_id'].values, df['x0'].values, df['y0'].values, df['dscale'].values,
            df['scale2'].values, df['theta'].values, df['alpha_rot'].values, df['camera_name'].values)


# --- ics_mcsActor/1.10.14a/python/mcsActor/mcsRoutines/dbRoutinesMCS.py:185-232
def writeFidToDB(db, fidSpot, mcsData, mcs_frame_id, fids):
    """
    Write the fiducial table to DB, combining with matched MCS data.

    fidSpot gives, per row of fids, the row of mcsData holding its spot, or -1 when no
    pass matched it or a later pass gave its spot to another fiducial. A fiducial the
    final pass clipped keeps the spot of the last pass that matched it; match_mask bit 4
    marks the fiducials the final pass matched.
    """

    # Prepare output columns
    nFids = len(fids)
    pfs_visit_id = mcs_frame_id // 100
    iteration = mcs_frame_id % 100

    # Prepare arrays for matched data
    spot_id = np.full(nFids, -1, dtype=int)
    pfi_center_x_mm = np.full(nFids, np.nan)
    pfi_center_y_mm = np.full(nFids, np.nan)

    matched = fidSpot >= 0
    spot_id[matched] = mcsData['spot_id'].to_numpy()[fidSpot[matched]]
    pfi_center_x_mm[matched] = mcsData['pfi_center_x_mm'].to_numpy()[fidSpot[matched]]
    pfi_center_y_mm[matched] = mcsData['pfi_center_y_mm'].to_numpy()[fidSpot[matched]]

    logging.info(f"Writing {len(fids)} fiducials to DB for frame {mcs_frame_id}")

    # Build DataFrame for DB insertion
    df = pd.DataFrame({
        'pfs_visit_id': np.repeat(pfs_visit_id, nFids),
        'iteration': np.repeat(iteration, nFids),
        'mcs_frame_id': np.repeat(mcs_frame_id, nFids),
        'fiducial_fiber_id': fids['fiducialId'],
        'spot_id': spot_id,
        'flags': np.repeat(0, nFids),  # or use your own flags
        'pfi_center_x_mm': pfi_center_x_mm,
        'pfi_center_y_mm': pfi_center_y_mm,
        'match_mask': fids['match_mask'] if 'match_mask' in fids.columns else np.repeat(0, nFids),
        'fiducial_tweaked_x_mm': fids[
            'fiducial_tweaked_x_mm'] if 'fiducial_tweaked_x_mm' in fids.columns else np.repeat(np.nan, nFids),
        'fiducial_tweaked_y_mm': fids[
            'fiducial_tweaked_y_mm'] if 'fiducial_tweaked_y_mm' in fids.columns else np.repeat(np.nan, nFids)
    })
    logging.info(f"fiducial_fiber_match DataFrame shape: {df.shape}")
    logging.info(f"fiducial_tweaked_x_mm: {df['fiducial_tweaked_x_mm'].values}")
    logging.info(f"fiducial_tweaked_y_mm: {df['fiducial_tweaked_y_mm'].values}")

    db.insert_dataframe("fiducial_fiber_match", df)
