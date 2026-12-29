# Copied verbatim from the summit version; do not edit the algorithms here.
# Source: ics_mcsActor/1.10.14a/python/mcsActor/Commands/McsCmd.py
import numpy as np

from . import transform as transformUtils
from . import mcsRoutines as mcsTools
from . import fiducials
from . import dbRoutinesMCS as dbTools


class McsCmd(object):

    # --- ics_mcsActor/1.10.14a/python/mcsActor/Commands/McsCmd.py:1009-1014
    def _safe_unpack_transform_result(self, result):
        """Unpack the result of updateTransform safely."""
        if len(result) >= 2:
            return result[0], result[1]  # ffid, dist
        else:
            raise RuntimeError(f"updateTransform returned unexpected number of values: {len(result)}")


    # --- ics_mcsActor/1.10.14a/python/mcsActor/Commands/McsCmd.py:1016-1152
    def establishTransform(self, cmd, altitude, insrot, frameID):

        """load the basic transformation and refine based on the fiducial fibre positions"""
        
        if self.fids is None:
            # Read fiducial and spot geometry
            fids = fiducials.Fiducials.read(self.butler)

            # need for fibreID later
            self.fids = fids
            
            # applying FF tweaks
            x_fid_mm = self.fids.x_mm.to_numpy().copy()
            y_fid_mm = self.fids.y_mm.to_numpy().copy()
            #x_fid_mm , y_fid_mm = tweakFiducials(x_fid_mm, y_fid_mm, inr=insrot, za=90.-altitude)
            self.fids.x_mm = x_fid_mm
            self.fids.y_mm = y_fid_mm
            cmd.inform(f'text="tweaked fiducials: {len(x_fid_mm)}, {len(y_fid_mm)}"')
            self.fids['fiducial_tweaked_x_mm'] = x_fid_mm
            self.fids['fiducial_tweaked_y_mm'] = y_fid_mm

        db = self.connectToDB(cmd)
        mcsData = db.query_dataframe(f'select spot_id, mcs_center_x_pix, mcs_center_y_pix '
                                     f'from mcs_data where mcs_frame_id = {frameID}')

        self.logger.info(f'Initiating the transformation function')
        
        # make sure pfiTransform is defined
        if 'rmod' in self.actor.cameraName.lower():
            altitude = 90.0
            insrot = 0
            pfiTransform = transformUtils.fromCameraName('usmcs', 
                altitude=altitude, insrot=insrot,nsigma=0, alphaRot=0)
        else:
            pfiTransform = transformUtils.fromCameraName(self.actor.cameraName, 
                altitude=altitude, insrot=insrot,nsigma=0, alphaRot=1)

        self.logger.info(f'Camera name: {self.actor.cameraName}')
        cmd.inform(f'text="camera name: {self.actor.cameraName} altitude = {altitude}"')
        cmd.inform(f'text="camera name: {self.actor.cameraName} rotation = {insrot}"')


        self.logger.info(f'Calcuating transformation using FF at outer region')
        
        fidMask = np.zeros(len(self.fids), dtype=int)
        # mcsData row of each fiducial's spot, from the last pass that matched it; -1 if none did
        fidSpot = np.full(len(self.fids), -1, dtype=int)

        # 使用 self.fids 而不是 fids
        self.fidsGood = self.fids[self.fids.goodMask]
        self.fidsOuterRing = self.fids[self.fids.goodMask & self.fids.outerRingMask]

        nFidsGood = len(self.fidsGood)
        nFidsOuterGood = len(self.fidsOuterRing)

        # check the exsitence of pfiTransformConfig
        try:
            pfiTransformConfig = self.actor.actorConfig['pfiTransform']
        except KeyError:
            raise RuntimeError("actorConfig['pfiTransform'] is missing")

        if 'rmod' in self.actor.cameraName.lower():
            result = pfiTransform.updateTransform(mcsData, self.fidsOuterRing,
                                                matchRadius=8.0,
                                                nMatchMin=0.1)
            ffid, dist = self._safe_unpack_transform_result(result)
        else:
            result = pfiTransform.updateTransform(mcsData, self.fidsOuterRing,
                                                matchRadius=pfiTransformConfig['matchRadiusOuterRing'],
                                                nMatchMin=pfiTransformConfig['nMatchMinOuterRing'])
            ffid, dist = self._safe_unpack_transform_result(result)

        nMatch = len(np.where(ffid > 0)[0])
        ffdist = dist[np.where(ffid > 0)[0]]
        q25, q75 = np.nanpercentile(ffdist, [25, 75])
        std = 0.741*(q75 - q25) 
        distThres=np.mean(ffdist)+3*std
        mcsTools.recordFiducialMatches(ffid, 1, fidMask, fidSpot)

        self.logger.info(f'Matched {nMatch} of {nFidsOuterGood} outer ring fiducial fibres')

        nsigma = 0
        pfiTransform.nsigma = nsigma
        pfiTransform.alphaRot = 0

        self.logger.info(f'Re-calcuating transformation using ALL FFs.')
        for i in range(2):
            if 'rmod' in self.actor.cameraName.lower():
                result = pfiTransform.updateTransform(mcsData, self.fidsGood,
                                                    matchRadius=distThres,
                                                    nMatchMin=0.1)
            else:
                result = pfiTransform.updateTransform(mcsData, self.fidsGood, 
                                                    matchRadius=distThres,
                                                    nMatchMin=pfiTransformConfig['nMatchMinAll'])
        
            ffid, dist = self._safe_unpack_transform_result(result)
            
            nMatch = len(np.where(ffid > 0)[0])
            self.logger.info(f'Matched {nMatch}  of {nFidsGood}  fiducial fibres with distance threshold {distThres}')
            ffdist = dist[np.where(ffid > 0)[0]]
            q25, q75 = np.nanpercentile(ffdist, [25, 75])
            std = 0.741*(q75 - q25) 
            distThres=np.mean(ffdist)+3*std
            mcsTools.recordFiducialMatches(ffid, 2*(i + 1), fidMask, fidSpot)

        nMatch = len(np.where(ffid > 0)[0])
        self.logger.info(f'Matched {nMatch}  of {nFidsGood}  fiducial fibres')

        self.logger.info(f'Writing transformation coefficients to DB.')
        db = self.connectToDB(cmd)
        t_frame,t_x0,t_y0,t_dscale,t_scale2,t_theta,t_alpha_rot,t_camera_name = dbTools.writeTransformToDB(db,
                                                                                                           frameID,
                                                                                                           pfiTransform,
                                                                                                           self.actor.cameraName,
                                                                                                           doCloseTransaction=True)
        cmd.inform(f'text="wrote transform to DB"')

        # Fix the format to avoid too many digits
        cmd.inform(f'text="parameters = {t_frame} {t_x0} {t_y0} {t_dscale} {t_scale2} {t_theta} {t_alpha_rot} {t_camera_name}"')
        
        self.logger.info(f'Apply transformation to MCS data points.')
        x_mm, y_mm = pfiTransform.mcsToPfi(mcsData['mcs_center_x_pix'].values,mcsData['mcs_center_y_pix'].values)
        mcsData['pfi_center_x_mm'] = x_mm.astype(np.float32)
        mcsData['pfi_center_y_mm'] = y_mm.astype(np.float32)

        # Preparing fids for writing to DB
        self.fids['match_mask']=fidMask

        db = self.connectToDB(cmd)
        dbTools.writeFidToDB(db, fidSpot, mcsData, frameID, self.fids)
        cmd.inform(f'text="wrote matched FF to opdb."')
        
        # save pfiTransform to class attribute
        self.pfiTrans = pfiTransform

        cmd.inform(f'text="PFI transformation method built"')
