# poseSandbox — joint mobility & segment-length reference pack

Compiled 2026-11-28 by 12 research agents (one per joint type) and merged by the lead session.
Companion data: `posesandbox_anthropometry_rom_references.csv` (1,122 rows: 596 ROM, 526 segment; 35 independent studies). Fingers and toes are out of scope: the hand and the foot are each treated as one rigid segment.

## Scope
- Model: MediaPipe PoseLandmarker *full* (BlazePose, 33 landmarks). Head landmarks 0–10 are excluded.
- In scope: shoulder, elbow, wrist, hip, knee, ankle (L/R share references), the trunk, and the **hand** (landmarks 15/17/19/21) and **foot** (27/29/31) as single rigid segments. No finger or toe joints.
- Segments: 11–12, 11–13, 13–15, hand (15/17/19/21), 11–23, 23–24, 23–25, 25–27, 27–29, foot (29–31), plus the mirrored right side.

## Hand and foot landmarks
- **Hand:** BlazePose (Bazarevsky et al. 2020, arXiv 2006.10204, Appendix A) puts 17/18 at the pinky #1 knuckle, 19/20 at the index #1 knuckle and 21/22 at the thumb #2 knuckle. Together with the wrist they give hand orientation, which also exposes forearm pronation/supination (not observable from 13→15 alone).
- **Foot:** Google gives no anatomical definition for `heel` (29/30) or `foot_index` (31/32). Toe tip is a plausible reading for `foot_index` but **unsourced**; check it on a lateral-view video.

## Edge → best-matching published dimension
Values are ANSUR II 2012 (Gordon et al. 2014, NATICK/TR-15/007) M / F mean ± SD unless stated. Every number is in the CSV with its page reference.

| Edge | Best match | M | F | Second reference | Expected landmark offset |
|---|---|---|---|---|---|
| 11–12 shoulder–shoulder | Biacromial breadth | 41.57 ± 1.92 cm | 36.53 ± 1.83 cm | Pheasant data via CityU (secondary): British, US, JP, HK | Landmark distance < biacromial (acromion lies lateral to the GH centre) |
| 11–13 upper arm | Acromion–radiale | 33.52 ± 1.75 | 31.12 ± 1.72 | NHANES 2021–23 acromion–olecranon: 39.6 / 36.2 (different endpoints, ~6 cm longer) | GH centre sits below the acromion |
| 13–15 forearm | Radiale–stylion | 26.79 ± 1.54 | 24.13 ± 1.52 | de Leva 1996: 251.3 / 247.1 mm | Small |
| Hand: breadth (≈ 17–19 distance) | Hand breadth, metacarpale II–V | 8.83 ± 0.44 | 7.82 ± 0.38 | Greiner 1991: 9.04 / 7.95 | Knuckle landmarks sit slightly inside the skin landmarks |
| Hand: length (context only) | Hand length, stylion to middle fingertip | 19.33 ± 0.99 | 18.11 ± 1.01 | Greiner 1991: 19.41 / 18.07 | No pose landmark at the fingertip; wrist-to-knuckle distances are shorter |
| 11–23 shoulder–hip (torso side) | Acromial height − trochanterion height (**our subtraction, not published; no SD**) | ≈54.0 | ≈49.0 | de Leva 1996 trunk segments (C7-referenced, overestimates) | Joint centres → a few cm shorter |
| 23–24 hip–hip | No population data for hip-joint-centre separation. Brackets: bicristal | 27.54 ± 1.75 | 27.33 ± 2.23 | de Leva bispinous 255.7 / 257.5 mm; ANSUR hip breadth (soft tissue) | HJC separation is narrower than all of these |
| 23–25 thigh | de Leva 1996 HJC–KJC | 422.2 mm | 368.5 mm | NHANES upper leg length 41.0 / 36.8 cm (seated, inguinal crease) | Closest match is de Leva |
| 25–27 shank | de Leva 1996 KJC–AJC | 440.3 mm | 438.6 mm | ANSUR II tibiale height 46.82 / 43.78, malleolus height 7.29 / 6.27 (heights, not lengths) | Tibiale–sphyrion (≈394 mm) runs ~4–5 cm shorter |
| 27–29 ankle–heel | Lateral malleolus height (vertical part only) | 7.29 ± 0.57 | 6.27 ± 0.51 | ANSUR 1988: 6.71 / 6.06 | Underestimates the oblique edge; horizontal malleolus–heel distance not found |
| Foot: 29–31 heel–foot_index | Foot length | 27.12 ± 1.31 | 24.63 ± 1.24 | de Leva 258.1 / 228.3 mm; Lee 2014 (Taiwan, pooled) 249.3 ± 15.7 mm; White 1982 | Depends on where foot_index sits |

**ANSUR II heights are floor-to-landmark, not lengths.** For segment-length distributions with true SDs, compute differences per subject from the public ANSUR II raw CSVs (https://www.openlab.psu.edu/ansur2/) rather than subtracting means.

## Physiological vs non-physiological
- **Published hypermobility thresholds (Beighton 1973, doi:10.1136/ard.32.5.413):**
  - Elbow hyperextension >10°
  - Knee hyperextension >10°
  - Palms flat on the floor with knees straight
  - Generalised hypermobility at ≥4/9 (adults); the total also includes 5th-finger and thumb items, which are out of scope here
- **Genu recurvatum:** ≥5° hyperextension, from a single abstract on a knee-OA cohort.
- **No published hypermobility thresholds were found** for the shoulder, hip, ankle, subtalar joint, wrist or trunk angles.
- **Upper bound of plausible poses:** treat ~mean + 3 SD of the healthy-adult norms as a soft limit (our heuristic, not sourced). Akhter & Black 2015 (CVPR; data at https://poseprior.is.tue.mpg.de/) give pose-conditioned limits learned from gymnasts.

## Coverage against the "≥2 independent references" requirement
Met, with ≥2 primary measured studies:
- **Shoulder:** flexion; external rotation at 0° abduction
- **Elbow:** flexion, extension, pronation, supination
- **Wrist:** flexion, extension, radial and ulnar deviation
- **Hip:** all six movements
- **Knee:** flexion, extension, hyperextension
- **Ankle:** dorsiflexion (knee bent), plantarflexion
- **Heel (subtalar):** inversion, eversion
- **Lumbar:** flexion, extension, lateral flexion
- **Segments:** all except 23–24 hip–hip (brackets only)

Not met (one source, secondary only, or none):
- **Shoulder:**
  - Abduction: Gill 2020 only.
  - Internal rotation and external rotation at 90° abduction: Vairo 2012 only.
  - Extension: textbook values via Horsley 2012 only.
  - Adduction and horizontal ab/adduction angles: none.
  - Best lead for all shoulder gaps: Fleisig 2023, *JSES Int*, n=6635, markerless motion capture. Its values are in supplementary Table A-1, which could not be retrieved.
- **Ankle:** knee-straight dorsiflexion (Baumbach 2014 only); inversion/eversion (Roaas 1982 only, men).
- **Trunk:**
  - Whole-trunk and thoracic rotation and lateral flexion: Oregon WCD (AMA-style norms) and Troke 2005 only.
  - Thoracic extension: none.
- **Tibial rotation:** none.

## Caveats when comparing these numbers to MediaPipe output
1. **Different angle definitions.** Clinical ROM comes from goniometers or inclinometers, in anatomical planes, from a defined neutral, often passive. MediaPipe angles are 3D vectors between landmarks. Shoulder, hip and trunk angles need a trunk- or pelvis-referenced frame before they can be compared.
2. **Different populations.** Most segment data are US Army (ANSUR, Greiner, White): young, fit and not civilian-representative. NHANES is civilian but only covers the upper arm and upper leg. Most ROM studies are small and some are single-sex: Roaas is men only; Macedo and Trudelle-Jackson are women only.
3. **Sources disagree; don't pool them.**
   - Ankle plantarflexion: Soucie ≈55–62° vs Roaas ≈40°.
   - Hip abduction: Macedo ≈62° vs Roaas ≈39°.
   - Hip adduction: Roaas 30.5° vs Macedo 14.3°.
   - Whole-foot inversion/eversion (≈28°) is much larger than isolated subtalar motion (5–12°).
4. **CDC data include children.** The CDC public-use dataset summary pools ages 2–69 and both sexes. Use the CDC web reference table (ages 20–44 and 45–69, by sex) for adults.
5. **Sign conventions differ.** Elbow and knee extension sign conventions vary between sources (see each row's notes). Hallaçeli 2014 prints a male passive-flexion SD of 35.18, which is probably a typo and is flagged.
6. **OCR-extracted values.** These come from scanned reports (Greiner, Beighton, Roaas tables) and a few are flagged in the notes. Spot-check them before using them as hard limits.
7. **2D projections.** Projected image coordinates foreshorten limbs, so use world coordinates. A per-subject calibration in the start pose (measure the person's own bone lengths, then flag drift) is stronger than population norms, which work better as a prior on that calibration.

## Lead-session verification
- **Spot-checks against the sources:**
  - CDC reference table: elbow flexion F 20–44 = 150.0 (149.1–150.9); M knee flexion 137.7; M ankle plantarflexion 54.6. All match.
  - de Leva 1996 Table 1 (forearm, trunk, shank, foot) and Table 4 shank KJC–AJC 440.3 / 438.6 mm. All match.
- **Not re-checked:** Gill 2020 could not be re-opened (PMC captcha).
- **DOIs:** four that agents left blank were filled from verified records:
  - Soucie 2011: 10.1111/j.1365-2516.2010.02399.x
  - de Leva 1996: 10.1016/0021-9290(95)00178-6
  - Beighton 1973: 10.1136/ard.32.5.413
  - Roaas 1982: 10.3109/17453678208992202
- **Access limits:** PMC and Europe PMC blocked agents intermittently. Several sources (McKay 2017 "1000 Norms", Zwerus 2019, Fleisig 2023 supplement, Boone & Azen 1979, AAOS/AMA primaries, Drillis & Contini ratios) were not read and contribute **no** numbers.

## CSV schema
`row_id, agent_joint, record_type (rom|segment), joint_or_segment, mediapipe_landmarks, mediapipe_indices, measured_side, movement_or_dimension, source_dimension_name, value_type, value, unit, sex, age_group, n, population, method, source_id, study_group, source_citation, year, doi, url, table_or_page, verified_from (full_text|table|abstract|secondary), notes`

- **Long format:** one statistic per row. Units are kept as published (deg, cm, mm, in).
- **`study_group`:** collapses aliases of the same study (e.g. the four Soucie/CDC keys), so you can count independent references.
- **`measured_side`:** parsed from the landmarks and notes; `pooled_or_unspecified` when the source does not say.

## Master reference list
| source_id | Citation | URL | Used for | Verified from | Rows |
|---|---|---|---|---|---|
| aaos_via_horsley2012 | Horsley IG, Pearson J, Green A, Rolf C. A comparison of the musculoskeletal assessments of the shoulder girdles of professional rugby players and professional soccer players. Sports Med Arthrosc Rehabil Ther Technol 2012;4:32 (Table 2 citing AAOS) doi:10.1186/1758-2555-4-32 | https://bmcsportsscimedrehabil.biomedcentral.com/articles/10.1186/1758-2555-4-32/tables/2 | shoulder | secondary | 5 |
| ama_via_horsley2012 | Horsley IG et al. Sports Med Arthrosc Rehabil Ther Technol 2012;4:32 (Table 2 citing AMA Guides) doi:10.1186/1758-2555-4-32 | https://bmcsportsscimedrehabil.biomedcentral.com/articles/10.1186/1758-2555-4-32/tables/2 | shoulder | secondary | 5 |
| amis_miller1982 | Amis AA, Miller JH. The elbow. Clin Rheum Dis 1982;8(3):571-593. PMID 7184689 | https://pubmed.ncbi.nlm.nih.gov/7184689/ | elbow | abstract | 6 |
| ansur1988_1989 | Gordon CC, Churchill T, Clauser CE, Bradtmiller B, McConville JT, Tebbetts I, Walker RA. 1988 Anthropometric Survey of U.S. Army Personnel: Summary Statistics Interim Report. NATICK/TR-89/027, 1989 | https://apps.dtic.mil/sti/pdfs/ADA209600.pdf | ankle_heel | table | 18 |
| ansur2_2014 | Gordon CC, Blackwell CL, Bradtmiller B, et al. 2012 Anthropometric Survey of U.S. Army Personnel: Methods and Summary Statistics. NATICK/TR-15/007. 2014 | https://apps.dtic.mil/sti/pdfs/ADA611869.pdf | ankle_heel, foot, forearm, hand, hip_hip, shank, shoulder_shoulder, stature, thigh, torso_side, upper_arm | full_text/table | 336 |
| ansur2_via_ncsu | NC State Ergonomics Center. Anthropometric Data for U.S. Adults (summary table, 2024) citing Gordon CC et al. 2014 ANSUR II | https://ergocenter.ncsu.edu/wp-content/uploads/sites/358/2026/02/01-Anthropometry-Summary-Tables.pdf | upper_arm | secondary | 8 |
| baumbach2014 | Baumbach SF, Brumann M, Binder J, Mutschler W, Regauer M, Polzer H. The influence of knee position on ankle dorsiflexion - a biometric study. BMC Musculoskelet Disord 2014;15:246 doi:10.1186/1471-2474-15-246 | https://link.springer.com/10.1186/1471-2474-15-246 | ankle | full_text | 32 |
| beighton1973 | Beighton P, Solomon L, Soskolne CL. Articular mobility in an African population. Ann Rheum Dis 1973;32:413-418 doi:10.1136/ard.32.5.413 | https://dupuytrens.org/DupPDFs/1973_Beighton.pdf | knee | full_text | 1 |
| beighton1973_via_eds | Beighton P, Solomon L, Soskolne CL. Articular mobility in an African population. Ann Rheum Dis 1973;32(5):413-418 (as presented by The Ehlers-Danlos Society) | https://www.ehlers-danlos.com/assessing-joint-hypermobility/ | elbow | secondary | 1 |
| beighton1973_via_litfl | Beighton P, Solomon L, Soskolne CL. Articular mobility in an African population. Ann Rheum Dis 1973;32(5):413-418 (as presented by LITFL) | https://litfl.com/beighton-score/ | elbow | secondary | 1 |
| beighton_pedrheum2012 | Beighton (1973) and Carter & Wilkinson criteria as tabulated in Pediatric Rheumatology 2012;10:16, Table 1 (authors not read on table page) doi:10.1186/1546-0096-10-16 | https://ped-rheum.biomedcentral.com/articles/10.1186/1546-0096-10-16/tables/1 | trunk | secondary | 2 |
| boone_azen1979 | Boone DC, Azen SP. Normal range of motion of joints in male subjects. J Bone Joint Surg Am 1979;61(5):756-759 | https://actaorthop.org/actao/article/download/28654/33535/82106 | heel | secondary | 4 |
| cdc_rom_dataset2010 | CDC (2010). Public Use Dataset for Normal Joint Range of Motion: Data Description and Sample Data Tables. CDC Stacks 153156 | https://stacks.cdc.gov/view/cdc/153156/cdc_153156_DS1.pdf | elbow | table | 40 |
| chan2019 | Chan O, Malhotra K, Buraimoh O, Cullen N, Welck M, Goldberg A, Singh D. Gastrocnemius tightness: a population based observational study. Foot Ankle Surg 2019;25(4):517-522 doi:10.1016/j.fas.2018.04.002 | https://pubmed.ncbi.nlm.nih.gov/30321953/ | ankle | abstract | 4 |
| chapleau2011 | Chapleau J et al. Comparison of universal goniometer and radiographic measurement of elbow ROM and carrying angle in healthy volunteers. Clin Orthop Relat Res 2011 doi:10.1007/s11999-011-1986-8 | https://pmc.ncbi.nlm.nih.gov/articles/PMC3183177 | elbow | table | 16 |
| chung1986 | Chung WK, Park DC, Chi KS. Range of Active Motion and Axial Angles of the Wrist Joint in Normal Adult Korean. J Korean Orthop Assoc 1986;21(6):993-1002 doi:10.4055/jkoa.1986.21.6.993 | https://synapse.koreamed.org/articles/1122791 | wrist | abstract | 8 |
| deleva1996 | de Leva P. Adjustments to Zatsiorsky-Seluyanov's segment inertia parameters. J Biomech 1996;29(9):1223-1230 doi:10.1016/0021-9290(95)00178-6 | https://ebm.ufabc.edu.br/wp-content/uploads/2013/12/Leva-1996.pdf | foot, forearm, hip_hip, shank, thigh, torso_side | full_text/table | 32 |
| faa_hfds2009_dodhdbk743a | FAA Human Factors Design Standard (HF-STD-001), Ch. 14 Anthropometry and biomechanics, Oct 2009; data from DOD-HDBK-743A (1991) | https://hf.tc.faa.gov/hfds/download-hfds/hfds_pdfs/Ch14_Anthropometry_and_biomechanics_Oct2009.pdf | forearm | secondary | 10 |
| gill2020 | Gill TK, Shanahan EM, Tucker GR, Buchbinder R, Hill CL. Shoulder range of movement in the general population: age and gender stratified normative data using a community-based cohort. BMC Musculoskelet Disord 2020;21:676 doi:10.1186/s12891-020-03665-9 | https://pmc.ncbi.nlm.nih.gov/articles/PMC7549223/ | shoulder | full_text | 40 |
| greiner1991 | Greiner TM. Hand Anthropometry of U.S. Army Personnel. NATICK/TR-92/011, 1991 | https://apps.dtic.mil/sti/pdfs/ADA244533.pdf | hand | table | 36 |
| hallaceli2014 | Hallaçeli H, Uruç V, Uysal HH, et al. Normal hip, knee and ankle range of motion in the Turkish population. Acta Orthop Traumatol Turc 2014;48(1):37-42 doi:10.3944/AOTT.2014.3113 | https://core.ac.uk/download/250034278.pdf | knee | full_text | 16 |
| hoppenfeld_via_horsley2012 | Horsley IG et al. Sports Med Arthrosc Rehabil Ther Technol 2012;4:32 (Table 2 citing Hoppenfeld) doi:10.1186/1758-2555-4-32 | https://bmcsportsscimedrehabil.biomedcentral.com/articles/10.1186/1758-2555-4-32/tables/2 | shoulder | secondary | 5 |
| kendall_via_horsley2012 | Horsley IG et al. Sports Med Arthrosc Rehabil Ther Technol 2012;4:32 (Table 2 citing Kendall FP, McCreary EK, Provance PG. Muscles Testing and Function, 4th ed, 1993) doi:10.1186/1758-2555-4-32 | https://bmcsportsscimedrehabil.biomedcentral.com/articles/10.1186/1758-2555-4-32/tables/2 | shoulder | secondary | 5 |
| khattak2022 | Khattak HG, Memon SI, Afzal K, Parveen R, Younus S, Saleem R. Does range of motion measurement and reference values differ?: a multi-centered study. Acta Sci Health Sci 2022;44:e59078 doi:10.4025/actascihealthsci.v44i1.59078 | https://www.redalyc.org/journal/3072/307274687027/307274687027.epub | elbow | table | 24 |
| kim2025 | Kim Y-K, Shin M, Seo J, Lee S-K, Lee H-S. Which Measuring Method Is Better for Reflecting Subtalar Joint Stiffness? J Clin Med 2025;14(6):1887 doi:10.3390/jcm14061887 | https://www.mdpi.com/2077-0383/14/6/1887 | heel | full_text | 12 |
| kitsoulis2010 | Kitsoulis P, Paraskevas G, Iliou K, Kanavaros P, Marini A. Clinical study of the factors affecting radioulnar deviation of the wrist joint. BMC Musculoskelet Disord 2010;11:9 doi:10.1186/1471-2474-11-9 | https://olympias.lib.uoi.gr/jspui/bitstream/123456789/23058/1/Kanavaros-2010-clinical%20study%20of.pdf | wrist | full_text | 7 |
| knee2018_recurvatum | Outcomes of total knee arthroplasty in degenerative osteoarthritic knee with genu recurvatum. Knee 2018;25(1):167-176 (PMID 29325837) doi:10.1016/j.knee.2017.10.008 | https://pubmed.ncbi.nlm.nih.gov/29325837/ | knee | abstract | 1 |
| lee2014 | Lee YC, Lin G, Wang MJJ. Comparing 3D foot scanning with conventional measurement methods. J Foot Ankle Res 2014;7:44 doi:10.1186/s13047-014-0044-7 | https://link.springer.com/content/pdf/10.1186/s13047-014-0044-7.pdf | foot | full_text | 4 |
| litfl_beighton | LITFL. Beighton Score (cites Beighton 1973) | https://litfl.com/beighton-score/ | knee | secondary | 1 |
| macedo2007 | Macedo LG. Normal Range of Motion of Joints in Female Subjects in Different Age Groups. MSc thesis, Department of Physical Therapy, University of Alberta | https://era.library.ualberta.ca/items/263d56ee-d002-4184-9008-0930aef2bf91/download/2c177510-1f7b-4e44-b651-e59afa5353dc | hip | table | 12 |
| mcmaster1976 | McMaster 1976 (as cited in Kim et al. 2025; primary not read) | https://www.mdpi.com/2077-0383/14/6/1887 | heel | secondary | 2 |
| milgrom1985 | Milgrom C, Simkin A, Margulies J, et al. The Normal Range of Subtalar Inversion and Eversion in Young Males as Measured by Three Different Techniques. Foot Ankle 1985;6(3):143-145 doi:10.1177/107110078500600304 | https://cris.bgu.ac.il/en/publications/the-normal-range-of-subtalar-inversion-and-eversion-in-young-male/ | heel | abstract | 2 |
| nakanishi2024 | Nakanishi S, Watanabe K, Ouchi K, Hakozaki M, Oi N, Konno S. Reference values of lumbar spine range of motion by sex and age based on the assessment of supine trunk lateral bending: a preliminary study. Fukushima J Med Sci 2024;70(1):25-33 doi:10.5387/fms.2023-24 | https://www.jstage.jst.go.jp/article/fms/70/1/70_2023-24/_html/-char/en | trunk | full_text | 24 |
| nhanes2025 | Fryar CD, Gu Q, Afful J, Carroll MD, Ogden CL. Anthropometric reference data for children and adults: United States, August 2021-August 2023. Vital Health Stat 3. 2025;(50):1-28 doi:10.15620/cdc/174595 | https://stacks.cdc.gov/view/cdc/174595/cdc_174595_DS1.pdf | thigh | table | 22 |
| nhanes_2025 | Fryar CD, Gu Q, Afful J, Carroll MD, Ogden CL. Anthropometric reference data for children and adults: United States, August 2021-August 2023. Vital Health Stat 3. 2025;(50):1-28 doi:10.15620/cdc/174595 | https://stacks.cdc.gov/view/cdc/174595/cdc_174595_DS1.pdf | upper_arm | table | 14 |
| oregon_wcd_2278l | Oregon Workers' Compensation Division. Form 440-2278L Spinal (Lumbar) Range of Motion worksheet | https://wcd.oregon.gov/WCDForms/2278L_pdf.pdf | trunk | full_text | 4 |
| oregon_wcd_2278t | Oregon Workers' Compensation Division. Form 440-2278T Spinal (Thoracic) Range of Motion worksheet | https://wcd.oregon.gov/WCDForms/2278T_pdf.pdf | trunk | full_text | 3 |
| pheasant_via_cityu | City University of Hong Kong Online Anthropometry, 18. Shoulder breadth (biacromial); data appear to derive from Pheasant & Haslegrave, Bodyspace (not named on page) | https://personal.cityu.edu.hk/meachan/Online%20Anthropometry/Chapter2/Ch2-18.htm | shoulder_shoulder | secondary | 24 |
| roaas1982 | Roaas A, Andersson GBJ. Normal range of motion of the hip, knee and ankle joints in male subjects, 30-40 years of age. Acta Orthop Scand 1982 doi:10.3109/17453678208992202 | https://actaorthop.org/actao/article/download/28654/33535/82106 | ankle, heel, hip, knee | full_text/secondary/table | 73 |
| schoenmarklin1993 | Schoenmarklin RW, Marras WS. Dynamic capabilities of the wrist joint in industrial workers. Int J Ind Ergon 1993;11:207-224 | https://stacks.cdc.gov/view/cdc/204524/cdc_204524_DS1.pdf | wrist | full_text | 16 |
| soucie2011 | Soucie JM, Wang C, Forsyth A, et al. Range of motion measurements: reference values and a database for comparison studies. Haemophilia 2011;17:500 doi:10.1111/j.1365-2516.2010.02399.x | https://archive.cdc.gov/www_cdc_gov/ncbddd/jointrom/index.html | ankle, knee, shoulder | table | 58 |
| soucie2011_cdc | CDC Joint Range of Motion Study, Reference Values for Normal Joint Range of Motion (data published as Soucie JM et al. 2011, Haemophilia 17:500-507) | https://archive.cdc.gov/www_cdc_gov/ncbddd/jointrom/index.html | elbow | table | 48 |
| soucie_cdc_ds | CDC. Public Use Dataset for Normal Joint Range of Motion: Data Description and Sample Data Tables (dataset of Soucie et al. 2011 Haemophilia 17:500) | https://stacks.cdc.gov/view/cdc/153156/cdc_153156_DS1.pdf | hip | table | 20 |
| soucie_cdc_ds2010 | CDC. Public Use Dataset for Normal Joint Range of Motion: Data Description and Sample Data Tables. 2010 | https://stacks.cdc.gov/view/cdc/153156/cdc_153156_DS1.pdf | ankle | table | 8 |
| troke2005 | Troke M, Moore A, Maillardet FJ, Cheek L. A normative database of lumbar spine ranges of motion. Manual Therapy 2005;10(3):198-206 | https://research.brighton.ac.uk/en/publications/a-normative-database-of-lumbar-spine-ranges-of-motion/ | trunk | abstract | 10 |
| trudellejackson2010 | Trudelle-Jackson E, Fleisher LA, Borman N, Morrow JR Jr, Frierson GM. Lumbar spine flexion and extension extremes of motion in women of different age and racial groups: the WIN Study. Spine 2010;35(16):1539-1544 doi:10.1097/BRS.0b013e3181b0c3d1 | https://pmc.ncbi.nlm.nih.gov/articles/PMC2888885 | trunk | table | 24 |
| vairo2012 | Vairo GL, Duffey ML, Owens BD, Cameron KL. Clinical descriptive measures of shoulder range of motion for a healthy, young and physically active cohort. Sports Med Arthrosc Rehabil Ther Technol 2012;4:33 doi:10.1186/1758-2555-4-33 | https://pmc.ncbi.nlm.nih.gov/articles/PMC3475119/ | shoulder | table | 56 |
| white1982 | White RM. Comparative Anthropometry of the Foot. NATICK/TR-83/010 (IPL-230), US Army Natick R&D Laboratories, Dec 1982 | https://apps.dtic.mil/sti/pdfs/ADA126189.pdf | foot | full_text | 12 |


---
# Appendix: per-joint findings (agent reports)

## Shoulder (MediaPipe 11/12): ROM and segment references


### ROM references

| source_id | Citation | URL | What it gives | Verified |
|---|---|---|---|---|
| soucie2011 | Soucie JM, Wang C, Forsyth A, et al. Range of motion measurements: reference values and a database for comparison studies. *Haemophilia* 2011;17:500 (CDC Normal Joint ROM study) | https://archive.cdc.gov/www_cdc_gov/ncbddd/jointrom/index.html ; https://stacks.cdc.gov/view/cdc/153156/cdc_153156_DS1.pdf | **Flexion only** (the only shoulder motion in the study). Mean and 95% CI by sex for ages 20-44 and 45-69. Pooled L/R mean and SD (n=674, ages 2-69) from the sample-data PDF. | CDC table. Instrument and active/passive are not stated on the fetched pages. DOI not verified, so the field is blank. |
| vairo2012 | Vairo GL, Duffey ML, Owens BD, Cameron KL. *Sports Med Arthrosc Rehabil Ther Technol* 2012;4:33. doi:10.1186/1758-2555-4-33 | https://pmc.ncbi.nlm.nih.gov/articles/PMC3475119/ | Table 3: mean and SD by sex (M 548, F 74, age ~18.8), dominant and non-dominant arm, active and passive. Covers flexion, ER at 0° abduction, IR and ER at 90° abduction, and cross-body adduction distance (CAD, cm). Goniometer, supine. | Full-text table |
| gill2020 | Gill TK, Shanahan EM, Tucker GR, Buchbinder R, Hill CL. *BMC Musculoskelet Disord* 2020;21:676. doi:10.1186/s12891-020-03665-9 | https://pmc.ncbi.nlm.nih.gov/articles/PMC7549223/ | Community cohort, n=2404, ages 20-91, no self-reported shoulder pain. Active flexion and abduction (Plurimeter-V inclinometer, standing) and active ER at the side (visual estimate to 5°). Mean and SD by sex and 5-year age band, L/R. Recorded rows: pooled sample, 25-29 and 60-64. The rest of Tables 1-3 is available at the URL. | Full text (via Europe PMC XML) |
| *_via_horsley2012 | Horsley IG et al. *Sports Med Arthrosc Rehabil Ther Technol* 2012;4:32, Table 2 "Reported normal ranges of glenohumeral joint range of movement" | https://bmcsportsscimedrehabil.biomedcentral.com/articles/10.1186/1758-2555-4-32/tables/2 | Textbook upper bounds (0-X°) from AAOS, Kendall/McCreary/Provance, Hoppenfeld and AMA for flexion, extension, abduction, medial rotation and lateral rotation. | **Secondary**. Horsley's reference list does not include AAOS, AMA or Hoppenfeld, so the primary editions are unknown. |

#### Coverage per movement (number of independent sources)
- **Flexion**: Soucie, Vairo, Gill, plus textbook ranges. At least 2 measured sources.
- **Abduction**: Gill (measured) plus textbook ranges. **Only one measured primary source.**
- **External rotation**: arm at side from Vairo (ER0) and Gill. At 90° abduction from Vairo only. Textbook ranges from 4 books.
- **Internal rotation**: Vairo (at 90° abduction) is the only measured source. Textbook ranges from 4 books (secondary). **Gap: only one measured primary source.**
- **Extension**: **no measured primary source.** Only textbook ranges via Horsley (AAOS 60, Kendall 45, Hoppenfeld 45, AMA 50).
- **Adduction**: **none found.**
- **Horizontal abduction/adduction (angle)**: **none found.** Vairo's CAD is a linear distance (cm) and is only a proxy for horizontal adduction.
- **Hypermobility threshold**: Beighton does not score the shoulder. No validated shoulder threshold was found or verified, so none was recorded.

#### Sources tried and not used
- Fleisig et al. 2023, *JSES Int* 7:132, doi:10.1016/j.jseint.2022.09.008 (https://pmc.ncbi.nlm.nih.gov/articles/PMC9937824/). n=6635, active ROM by markerless motion capture (DARI/Captury). It covers all six movements, including extension and horizontal abduction, and is methodologically the closest match to a webcam pose model. The numbers are only in Fig. 1 and supplementary Table A-1, which I could not access. It is worth retrieving manually.
- McKay et al. 2017, *Neurology* 88:36 (1000 Norms). It reports shoulder IR and ER, but the values are in an image table and a .docx supplement. PMC returned a captcha.
- Open Orthop J 2013 (doi:10.2174/1874325001307010310), Table 2. It has extension and adduction, but the values are implausible for total shoulder motion (e.g. active abduction 82.7°, flexion 116.7°), which suggests glenohumeral-only or a transcription error. The primary source is unknown, so I excluded it.
- NASA RP-1024 Vol III (uvic PDF) is a bibliography only. NASA TP-3613 and TP-2010-216122 contain no usable unsuited normative tables in the text.

### Segment references

| source_id | Citation | URL | Dimensions |
|---|---|---|---|
| ansur2_2014 | Gordon CC et al. 2012 Anthropometric Survey of U.S. Army Personnel. NATICK/TR-15/007 (2014) | https://apps.dtic.mil/sti/pdfs/ADA611869.pdf | Biacromial breadth (p.59-60), bideltoid breadth (p.65-66), acromion-radiale length (p.49-50). M n=4082, F n=1986. Mean, SD, min, max, p1/5/50/95/99, in cm. |
| ansur2_via_ncsu | NC State Ergonomics Center summary table, citing ANSUR II | https://ergocenter.ncsu.edu/wp-content/uploads/sites/358/2026/02/01-Anthropometry-Summary-Tables.pdf | ANSUR II shoulder-elbow length, p5/50/95 and SD, in inches. Secondary and **not independent** of ansur2_2014. The page lacks column labels, so the men/women assignment is inferred from the values. |
| nhanes_2025 | Fryar CD et al. Vital Health Stat 3 No. 50 (2025), NHANES Aug 2021-Aug 2023. doi:10.15620/cdc/174595 | https://stacks.cdc.gov/view/cdc/174595/cdc_174595_DS1.pdf | Table 18 upper arm length (posterior acromion to olecranon tip). Adults 20+ and 20-29 by sex: n, mean, p5/50/95, in cm. Only SE is given, not SD. |
| pheasant_via_cityu | CityU Hong Kong "Online Anthropometry" Ch2-18, shoulder breadth (biacromial) | https://personal.cityu.edu.hk/meachan/Online%20Anthropometry/Chapter2/Ch2-18.htm | Biacromial p5/50/95 and SD in mm for British 19-65, US 19-65, Japanese and Hong Kong adults by sex. Secondary. The primary source is not named on the page; I believe it is Pheasant & Haslegrave, *Bodyspace*, but that is my inference and is unverified. No n is given. |

#### Edge mapping
- **(11,12) shoulder-shoulder → biacromial breadth.** Sources: ANSUR II and Pheasant/CityU (2 independent). The acromion tips are lateral to the glenohumeral (GH) centres, and MediaPipe 11/12 sits roughly at the GH centre/deltoid surface. Expect the landmark distance to be somewhat **less** than biacromial, though the offset depends on the model; I found no source quantifying it. Bideltoid breadth (ANSUR II) is a soft-tissue outer bound and should be well above the 11-12 distance. Biacromial is also affected by shoulder protraction/elevation, so the 11-12 distance is not constant during arm movement.
- **(11,13)/(12,14) upper arm → acromion-radiale (ANSUR II) and acromion-olecranon "upper arm length" (NHANES).** These are 2 independent sources but **different dimensions**. Acromion-olecranon reaches the back of the flexed elbow, so it is about 6 cm longer in the means (M 39.6 vs 33.5 cm; F 36.2 vs 31.1 cm), mainly because of the dimension definitions; the survey populations also differ. The GH-centre-to-elbow-centre distance (what MediaPipe approximates) is probably closest to acromion-radiale. Even so, the GH centre lies a few cm below the acromion, so expect some offset; I did not verify its size.

#### Gaps
- No stature-ratio (Drillis & Contini / Winter) row was verified for shoulder width or upper arm. The CNB2025 abstract and OPEN Design Lab pages did not show the coefficients.
- ANSUR II shoulder-elbow length was not read from the primary PDF (it falls beyond offset 200k). It is recorded only as the secondary NCSU summary.
- Measured primary data for shoulder extension, adduction and horizontal ab/adduction (angles) are missing. Fleisig 2023 Table A-1 is the best lead.

## Elbow (MediaPipe 13/14) and forearm edge (13-15 / 14-16): findings


### ROM references

| source_id | Citation / URL | What it gives | Verified from |
|---|---|---|---|
| soucie2011_cdc | CDC Joint ROM Study reference values (published as Soucie et al. 2011, Haemophilia 17:500). https://archive.cdc.gov/www_cdc_gov/ncbddd/jointrom/index.html | Flexion, extension, pronation, supination. Mean and 95% CI by sex, age 20-44 and 45-69 (child strata are on the page but not recorded) | Web table. Instrument, active/passive and stratum n are not shown on the page |
| cdc_rom_dataset2010 | CDC (2010) Public Use Dataset for Normal Joint ROM: Sample Data Tables. https://stacks.cdc.gov/view/cdc/153156/cdc_153156_DS1.pdf | n=674, ages 2-69 pooled with both sexes. Left/right mean, SD, min, max for flexion, extension (deficit, negative), hyperextension (separate variable), pronation, supination | PDF table. Same cohort as above, so not independent of it |
| chapleau2011 | Chapleau J et al., Clin Orthop Relat Res 2011. doi:10.1007/s11999-011-1986-8. https://pmc.ncbi.nlm.nih.gov/articles/PMC3183177 | Flexion and extension only. Goniometer vs radiograph, n=51 (102 elbows), ages 19-50. Mean, SD, range | Table 1 |
| khattak2022 | Khattak HG et al., Acta Sci Health Sci 2022;44:e59078. doi:10.4025/actascihealthsci.v44i1.59078. https://www.redalyc.org/journal/3072/307274687027/307274687027.epub | All 4 movements. Females only (n=600 total), passive, goniometer. Mean and SD for ages 15-25, 26-35, 36-45 | Table 2. Low quality: extension is 0±0, the instrument is described inconsistently, and per-group n is missing |
| amis_miller1982 | Amis AA, Miller JH. The elbow. Clin Rheum Dis 1982;8:571-93. https://pubmed.ncbi.nlm.nih.gov/7184689/ | Adult male active E/F 0/142. P/S 75/80 measured at the wrist, 65/95 at the hand grip | Abstract only. This is a review, so the primary data source is unknown |
| beighton1973_via_eds / _via_litfl | Beighton, Solomon & Soskolne 1973, Ann Rheum Dis 32:413, quoted by https://www.ehlers-danlos.com/assessing-joint-hypermobility/ and https://litfl.com/beighton-score/ | Elbow hyperextension >10° scores 1 point per side (value_type=threshold_hypermobility) | Secondary. The primary paper was not fetched |

Independent coverage per movement:
- **Flexion:** CDC, Chapleau, Khattak, Amis.
- **Extension/hyperextension:** CDC, Chapleau, Khattak.
- **Pronation and supination:** CDC, Khattak, Amis.

Khattak and Amis are both weak, so the pronation/supination corroboration is thin. Zwerus et al. (Shoulder Elbow, PMC6555111) would be the better second source, but PMC returned a reCAPTCHA page and no values were read.

Sign conventions differ:
- CDC reference table: positive extension = hyperextension past 0 (F 20-44: 4.7°; M 20-44: 0.8°).
- CDC dataset: extension is the deficit (≤0), with hyperextension in a separate variable (mean 3.9°, max 22°).
- Chapleau: extension is positive (13.0 ± 6.5°), and the authors say this is partly an artefact of their landmark choice.

Pick one convention before comparing. Women show about 4-5° more extension and supination than men in the CDC data.

### Segment references (edge 13-15 / 14-16)

| source_id | Dimension | Values | Verified from |
|---|---|---|---|
| ansur2_2014 | Radiale-Stylion Length (dim 67, pp. 177-178) | F 24.13 ± 1.52 cm (n=1986); M 26.79 ± 1.54 cm (n=4082). Min, max and p1/5/50/95/99 also recorded | Full text. https://apps.dtic.mil/sti/pdfs/ADA611869.pdf |
| ansur2_2014 | Forearm-Hand Length (dim 40) | Olecranon to dactylion III: F 43.99 ± 2.34 cm; M 48.02 ± 2.33 cm | Full text |
| ansur2_2014 | Forearm-Center of Grip Length (dim 37) | Olecranon to grip centre: F 31.77 ± 1.80 cm; M 34.90 ± 1.80 cm | Full text |
| deleva1996 | Forearm, radiale-stylion (Table 1) | F 247.1 mm (n=15, mean age 19); M 251.3 mm (n=100, mean age 24). Means only. These were estimated from Zatsiorsky data, not measured directly | Full text. doi:10.1016/0021-9290(95)00178-6 (DOI resolves). PDF: https://ebm.ufabc.edu.br/wp-content/uploads/2013/12/Leva-1996.pdf |
| faa_hfds2009_dodhdbk743a | Elbow-fingertip (#27), elbow-grip (#23) | p1/5/50/95/99 by sex, in cm. No n or SD | Secondary (FAA HFDS ch. 14, data from DOD-HDBK-743A). https://hf.tc.faa.gov/hfds/download-hfds/hfds_pdfs/Ch14_Anthropometry_and_biomechanics_Oct2009.pdf |

#### How the MediaPipe edge maps to these dimensions
- **Best match: radiale-stylion (ANSUR II, de Leva).** Radiale is the top of the radial head, slightly distal to the elbow flexion axis. Stylion is the tip of the radial styloid, slightly distal and lateral to the wrist joint centre. Both ends shift distally by similar amounts, so the MediaPipe elbow-wrist distance should be about the same length, give or take roughly 1-2 cm. This is my estimate, not a sourced number.
- **Forearm-hand and elbow-fingertip** run from the posterior olecranon to the middle fingertip. They include the hand and are measured from the back of the elbow, not its centre, so treat them only as an upper bound. A source that gives only these must not be used directly for 13-15.
- **Forearm-center-of-grip and elbow-grip** also run from the posterior olecranon, and end past the wrist inside the palm. Cross-check only.
- **de Leva male mean (25.1 cm) is about 1.7 cm below ANSUR II male (26.8 cm).** The likely causes are the small, young Russian sample and the fact that de Leva's lengths are estimates, not direct measurements. The ANSUR II and de Leva female values agree within 0.6 cm.

### Caveats and gaps
- ANSUR II is US Army personnel. They are fitter and younger than the general population, and the age range was not checked.
- None of the ROM sources is motion capture. All are goniometric or radiographic, or the method is unstated. Goniometer limits of agreement are about ±7° for flexion and ±10° for extension (Chapleau Table 2). MediaPipe 2D/3D angles will add their own error on top.
- Pronation and supination are rotations about the forearm long axis. With 13/15 alone they **cannot be observed**. They need the hand landmarks (17/19/21) or a wrist-orientation model.
- Not obtained:
  - Drillis & Contini ratio of stature for the forearm (no accessible source with the number).
  - Boone & Azen 1979 and AAOS values (paywalled, or the table was not reproduced in what I fetched).
  - NASA-STD-3000 ROM table (site unreachable).
  - Zwerus 2019 (PMC blocked).
- Soucie 2011 DOI not verified (doi.org fetch failed), so it is left blank in the CSV.

## Wrist (MediaPipe 15/16): ROM and hand-size context


### References

| source_id | Citation | URL | What it gives |
|---|---|---|---|
| schoenmarklin1993 | Schoenmarklin RW, Marras WS. Dynamic capabilities of the wrist joint in industrial workers. Int J Ind Ergon 1993;11:207-224 | https://stacks.cdc.gov/view/cdc/204524/cdc_204524_DS1.pdf | Table 2 (p. 213): flexion, extension, radial and ulnar deviation, mean/SD, dominant and non-dominant hand. n=39 (22 M, 17 F), age mean 41.7. Biaxial electrogoniometer, active dynamic trials. Read in full text. |
| chung1986 | Chung WK, Park DC, Chi KS. Range of Active Motion and Axial Angles of the Wrist Joint in Normal Adult Korean. J Korean Orthop Assoc 1986;21(6):993-1002. doi:10.4055/jkoa.1986.21.6.993 | https://synapse.koreamed.org/articles/1122791 | Abstract: active goniometer ROM. Flexion 73.9±6.4, extension 65.9±5.2, ulnar deviation 28.3±5.1, radial deviation 18.6±2.6 deg. n=120, age 20-49. Read in abstract only. |
| kitsoulis2010 | Kitsoulis P et al. Clinical study of the factors affecting radioulnar deviation of the wrist joint. BMC Musculoskelet Disord 2010;11:9. doi:10.1186/1471-2474-11-9 | https://olympias.lib.uoi.gr/jspui/bitstream/123456789/23058/1/Kanavaros-2010-clinical%20study%20of.pdf | Radial deviation (Tables 5, 11), total radioulnar arc (Table 1), and ulnar deviation (overall mean 45, from the Discussion). n=300, age 18-24. Goniometer, active. Read in full text. |
| ansur2_2014 | Gordon CC et al. 2012 Anthropometric Survey of U.S. Army Personnel. NATICK/TR-15/007 (2014) | https://apps.dtic.mil/sti/pdfs/ADA611869.pdf | Hand Length (dim 44, p. 131) and Hand Breadth (dim 42, p. 127). Mean, SD, min, max, p1-p99 by sex. n = 4082 M, 1986 F. |
| greiner1991 | Greiner TM. Hand Anthropometry of U.S. Army Personnel. NATICK/TR-92/011 (1991) | https://apps.dtic.mil/sti/pdfs/ADA244533.pdf | Hand Length Measured (No. 59, p. 159) and Hand Breadth Measured (No. 63, p. 167). Mean, SD, min, max, p1-p99 by sex. n = 1003 M, 1304 F. |

Each ROM movement has 2 or more independent references:
- Flexion and extension: schoenmarklin1993, chung1986.
- Radial deviation: schoenmarklin1993, chung1986, kitsoulis2010.
- Ulnar deviation: schoenmarklin1993, chung1986, kitsoulis2010 (Discussion mean only).

Each hand dimension has 2 references.

### Mapping to MediaPipe

- **Wrist ROM.** MediaPipe has no direct wrist-angle output. It has to be estimated from the angle between the forearm vector (13→15) and a hand vector built from 15, 17, 19 and 21:
  - Flexion/extension needs the hand-plane normal or a sagittal-plane projection.
  - Radial/ulnar deviation is in the palm plane.

  The MediaPipe wrist point is roughly at the wrist centre, not at the radiocarpal axis. That mismatch, plus the 3D depth noise, means accuracy of about ±10° should not be assumed without validation (unsourced judgement).
- **Hand length** (wrist to middle fingertip) maps to no MediaPipe edge. It is context for the wrist–index (15-19), wrist–pinky (15-17) and wrist–thumb (15-21) edges. BlazePose "index" and "pinky" are hand points proximal to the fingertips. I did not find their exact anatomical placement documented (unsourced), so those edges should come out well below hand length. Palm length (ANSUR II dim 65, p. 173) is probably the closer match, but I did not extract it.
- **The two hand-length definitions differ:**
  - ANSUR II measures from **stylion** (radial styloid tip).
  - Greiner's digitizer variant measures from the **wrist-crease baseline**. For the "Measured" variant (No. 59) the report says only "measured directly", so the crease landmark is assumed, not confirmed.

  The two still agree closely (M 19.33 vs 19.41 cm, F 18.11 vs 18.07 cm).
- **Hand breadth** (metacarpale II to metacarpale V) is the closest population dimension to the pinky–index edge (17-19). The match depends on whether MediaPipe 17/19 sit near the metacarpal heads, which is not verified.

### Caveats

- **Schoenmarklin values come from fast dynamic trials.** They are lower than static goniometric ROM: flexion about 60 vs 74 in Chung. Treat them as conservative limits.
- **Chung is abstract-only.** The OCR is garbled and the labels were inferred from context. Sex and side splits exist only in the full text, which I did not read.
- **Kitsoulis radial deviation is high** (about 28-29°, against 18-21° in the other two). It is a young sample and uses a surface-landmark centre of rotation. Its ulnar deviation of 45 is a single Discussion figure with no SD.
- **Greiner OCR problems:**
  - The male minimum hand length prints as 16.90 cm next to 5.65 in, which do not match.
  - Sex columns were assigned from t-test degrees of freedom and value magnitudes.
- **Both hand-size sources are US Army samples** (1988 and 2012), so they are not fully independent of each other and not civilian. I found no civilian survey I could open: the PMC and Thieme pages were blocked by bot checks.
- **No sex-stratified ROM numbers** were captured.

### Gaps

- I did not get the CDC Soucie 2011 wrist data. The public dataset description I read covers only hip, knee, ankle, shoulder and elbow.
- I could not read Boone & Azen 1979, the AAOS tables or McKay 2017 1000 Norms: PMC, PubMed and Europe PMC were blocked or rate-limited.
- I found no published wrist-angle hypermobility threshold. Beighton's thumb-to-forearm item is a combined thumb and wrist manoeuvre, not a wrist angle, so I recorded no `threshold_hypermobility` rows.
- Ryu et al. 1991 (J Hand Surg 16:409, doi:10.1016/0363-5023(91)90006-W) gives *functional* ADL maxima, not maximum ROM: extension 60, flexion 54, ulnar 40, radial 17 deg, n=40. It is listed here only and is not in the CSV.

## Torso / trunk: reference findings (MediaPipe 11/12 shoulders, 23/24 hips)

`torso.csv` has 137 rows: 60 ROM rows and 77 segment rows.

### References

#### ROM
1. **troke2005**: Troke M, Moore A, Maillardet FJ, Cheek L. A normative database of lumbar spine ranges of motion. *Manual Therapy* 2005;10(3):198-206. https://research.brighton.ac.uk/en/publications/a-normative-database-of-lumbar-spine-ranges-of-motion/
   - Sample: n=405 asymptomatic adults aged 16-90 (196 F, 209 M), tested standing with a modified CA6000 electrogoniometer.
   - I could only read the abstract. It gives the change from youngest to oldest: flexion 73 to 40 deg, extension 29 to 6 deg, lateral flexion 28 to 14 deg per side. Axial rotation has a median of 7 deg each way and does not change with age.
   - The means and centiles by sex are in an online appendix that I did not read. The DOI was not shown on the page, so it is left blank.
2. **oregon_wcd_2278l / 2278t**: Oregon Workers' Compensation Division inclinometer worksheets.
   - Lumbar: https://wcd.oregon.gov/WCDForms/2278L_pdf.pdf gives flexion 60, extension 25, lateral flexion 25 each side.
   - Thoracic: https://wcd.oregon.gov/WCDForms/2278T_pdf.pdf gives flexion 50 and rotation 30 each side.
   - These are regulatory norms with no sample behind them. They match the AMA Guides inclinometer norms, but I did not read the AMA Guides themselves. Treat the AMA link as unverified.
3. **trudellejackson2010**: Trudelle-Jackson E et al. *Spine* 2010;35(16):1539-44. doi:10.1097/BRS.0b013e3181b0c3d1. https://pmc.ncbi.nlm.nih.gov/articles/PMC2888885
   - Women only: 807 analysed. The CSV holds the White subgroup (n=619) by age group 20-39, 40-59 and 60+.
   - Measured with dual inclinometers as "extremes of motion", with mean and SD for true lumbar and gross flexion and extension.
   - Extension is not zeroed to lordosis, so true lumbar extension (about 57 deg) is larger than gross extension. These numbers are not comparable to ROM measured from neutral.
   - African-American women are in the paper's Table 2 but not in the CSV.
4. **nakanishi2024**: Nakanishi S et al. *Fukushima J Med Sci* 2024;70(1):25-33. doi:10.5387/fms.2023-24
   - Supine lateral bending measured on radiographs (T12-S1), M/F by decade, n=5 per sex per decade.
   - The text I read does not say whether the value is per side or the full left-to-right arc. The sample is very small.
5. **beighton_pedrheum2012**: Beighton trunk criterion as tabulated in *Pediatric Rheumatology* 2012;10:16, Table 1. https://ped-rheum.biomedcentral.com/articles/10.1186/1546-0096-10-16/tables/1
   - Criterion: forward flexion with knees straight, palms flat on the floor, worth 1 point. A total of 4/9 or more indicates hypermobility.
   - This is a secondary source. The primary is Beighton et al., *Ann Rheum Dis* 1973, which I did not read.

#### Segment
6. **ansur2_2014**: Gordon CC et al. ANSUR II, NATICK/TR-15/007. https://apps.dtic.mil/sti/pdfs/ADA611869.pdf
   - Mean, SD, min and max for F (n=1986) and M (n=4082).
   - Dimensions: acromial height, trochanterion height, suprasternale height, stature, sitting height, acromial height sitting, cervicale height sitting.
7. **deleva1996**: de Leva P. *J Biomech* 1996;29:1223-30. https://ebm.ufabc.edu.br/wp-content/uploads/2013/12/Leva-1996.pdf
   - Table 1, F/M: whole trunk (cervicale to hip-joint-centre intersection) 690.1/709.3 mm, plus the upper, middle and lower trunk parts.
   - Table 3: trochanterion to suprasternale 532.1/535.1 mm, which is 61.64%/61.53% of the trochanterion-vertex length.
   - Reference statures: 173.5/174.1 cm.
   - The DOI is the standard one for this paper. I did not re-read it on the page.

### Mapping MediaPipe edges (11,23)/(12,24) to source dimensions
- **Best proxy:** ANSUR acromial height minus trochanterion height. This is the standing vertical distance from acromion to trochanter: F 133.51 − 84.54 ≈ 49.0 cm, M 144.07 − 90.09 ≈ 54.0 cm.
  - This is a difference of means, so no SD is available for it. I did the subtraction myself; it is not a published number.
  - MediaPipe's shoulder sits near the glenohumeral centre, inferior and medial to the acromion. Its hip sits near the hip joint centre, medial to the trochanter and at about the same height or slightly above.
  - Net effect: the vertical component of the MediaPipe edge should come out a few cm shorter than acromion−trochanterion. The 3D edge is also slightly oblique, because shoulder width is greater than hip-joint-centre width.
- **de Leva's trochanterion–suprasternale (≈53 cm)** is a second, independent proxy. Suprasternale height is close to acromial height in ANSUR (132.97 vs 133.51 cm in F).
- **de Leva's whole trunk (cervicale–hip-joint-centre, ≈69–71 cm)** starts at C7, which is above the shoulder line. It overestimates the MediaPipe edge.
- **Sitting-height context:** sitting height minus the head is roughly cervicale height sitting (F 62.4, M 67.9 cm). Seat-to-acromion is F 56.3, M 60.3 cm. Both include the pelvis below the hip joint centre.

### Caveats and gaps
- **Drillis & Contini / Winter stature ratios: NOT recorded.** I could not find a readable source showing the ratios (e.g. shoulder height and trochanter height as a fraction of H), and I did not enter them from memory.
- **No measured whole-trunk rotation or lateral flexion data.** Troke and Oregon cover lumbar movements only; the Oregon thoracic sheet gives only flexion and rotation norms.
  - No open-access normative motion-capture study of thoracolumbar/whole-trunk rotation or lateral flexion could be read. PMC table pages were blocked by a captcha, and van Herp 2000 (*Rheumatology*) gives no numbers in its abstract.
  - Thoracic extension and lateral flexion have no reference.
  - The NASA-STD-3000/3001 trunk ROM tables were not checked.
- **Lumbar ROM vs what MediaPipe sees.** A shoulder–hip angle measures thoracolumbar spine plus pelvis, not lumbar spine alone. Expect larger flexion from MediaPipe than the lumbar-only norms (compare gross vs true lumbar in Trudelle-Jackson). The 7 deg lumbar rotation from Troke will underestimate shoulder-line vs hip-line rotation, because most of that rotation is thoracic (Oregon norm 30 deg per side).
- **Populations:** US Army (ANSUR), UK community sample (Troke), US women (Trudelle-Jackson), small Japanese sample (Nakanishi).

## Hip (MediaPipe 23/24): ROM and segment references

### References
1. **roaas1982**: Roaas A, Andersson GBJ. Normal range of motion of the hip, knee and ankle joints in male subjects, 30–40 years of age. Acta Orthop Scand 1982. doi:10.3109/17453678208992202. PDF: https://actaorthop.org/actao/article/download/28654/33535/82106
   - Gives passive ROM for all 6 hip movements, R and L mean (SD), n=105 males (210 hips). Ordinary goniometer, AAOS 1965 technique, read to the nearest 5°. Positions: flexion supine; extension and rotations prone with knee flexed; abd/adduction supine. Observed ranges are in the Results text.
   - Table I also has AAOS and Boone & Azen comparison columns. The text extraction garbled those columns, so I did **not** record them.
2. **macedo2007**: Macedo LG. *Normal Range of Motion of Joints in Female Subjects in Different Age Groups*. MSc thesis, University of Alberta, 2007. https://era.library.ualberta.ca/items/263d56ee-d002-4184-9008-0930aef2bf91/download/2c177510-1f7b-4e44-b651-e59afa5353dc
   - Gives passive ROM for all 6 movements, mean (SD) with sides pooled (R/L are in the notes column). n=90 Caucasian females aged 18–59, standard goniometer, Norkin & White protocol. Source: Table 6, p.106.
   - The active values and the age-group breakdowns (Tables 12/16) came through garbled, so I did not record them.
3. **soucie_cdc_ds**: CDC Public Use Dataset for Normal Joint ROM, Data Description and Sample Data Tables (the dataset behind Soucie et al. 2011, Haemophilia 17:500). https://stacks.cdc.gov/view/cdc/153156/cdc_153156_DS1.pdf
   - Gives hip flexion and extension only, L/R mean, SD, median, min and max. n=674, ages 2–69 **with sexes and ages pooled**. This sample-table document has no sex or age split.
4. **ansur2_2014**: Gordon CC et al., 2012 ANSUR II Methods and Summary Statistics, NATICK/TR-15/007 (2014). https://apps.dtic.mil/sti/pdfs/ADA611869.pdf
   - Measurements recorded: Hip Breadth (p.144), Bicristal Breadth (pp.63–64), Trochanterion Height (pp.209–210), Lateral Femoral Epicondyle Height (pp.159–160) and Stature (pp.193–194).
   - For each: F n=1986 and M n=4082, with mean, SD, min, max, p5, p50 and p95, in cm.
5. **nhanes2025**: Fryar CD et al. Anthropometric reference data, US, Aug 2021–Aug 2023. Vital Health Stat 3(50), 2025. doi:10.15620/cdc/174595. https://stacks.cdc.gov/view/cdc/174595/cdc_174595_DS1.pdf
   - Upper leg length from Table 20: men and women aged 20+, plus decade strata. Gives mean, p5/p50/p95 and SE. No SD is reported; the SE is in the notes column.
6. **deleva1996**: de Leva P. J Biomech 1996;29:1223. https://ebm.ufabc.edu.br/wp-content/uploads/2013/12/Leva-1996.pdf
   - Thigh HJC–KJC length from Table 4: F 368.5 mm, M 422.2 mm.
   - Thigh iliospinale–tibiale length from Table 1.
   - Bispinous (ASIS) breadth from Table 3.
   - All are means only, with no SD. The DOI and the volume/issue/page range were written from memory and were not re-read from the PDF.

### Edge mapping
- **(23,24) hip–hip.** MediaPipe hip keypoints are trained on COCO-style hip labels. They sit near the greater trochanter/HJC level and inside the silhouette, so the best anatomical match is **hip joint centre separation**. I found **no population mean/SD for inter-HJC distance**: Hara 2016 Sci Rep 6:37707 gives HJC coordinates only, and Hujazi 2016 has nothing relevant. Recorded as bracketing proxies:
  - **ANSUR II Hip Breadth**: maximal soft-tissue breadth at the trochanters. This is an *upper bound*; expect MediaPipe hip–hip to be clearly shorter.
  - **Bicristal (bi-iliac crest) breadth** (ANSUR II) and **bispinous (ASIS) breadth** (de Leva): bony pelvic widths lying above the hip landmarks. HJC separation is narrower than the inter-ASIS width.
  - Bitrochanteric (bony) breadth was not found in an open source.
- **(23,25)/(24,26) thigh.** Best match is **HJC–KJC length** (de Leva Table 4).
  - **NHANES upper leg length** runs from the inguinal crease to the distal femur, measured seated. Its proximal end is anterior to and below the HJC, so it should be shorter than HJC–KJC.
  - **ANSUR II trochanterion height and lateral femoral epicondyle height** are heights, not lengths. Their difference approximates trochanter-to-knee-pivot length. I did not compute it: the source has no paired SD, and the spec says not to convert.
  - de Leva's iliospinale–tibiale length starts at the ASIS and is too long for this edge; I kept it for reference only.

### Caveats
- **ROM methods differ.** All three ROM sources are goniometric.
  - Roaas measured rotation prone with the hip extended. Macedo used the Norkin & White protocol: rotation seated at 90° hip flexion, and abduction possibly bilateral, which I did not verify.
  - Macedo's abduction (~62°) is far above Roaas (~39°). This is very likely a protocol or sex effect. Check the original page before using it as a limit.
  - Roaas adduction (30.5°) is about twice Macedo's (14.3°).
- **Soucie extension** (~18.5°) is measured to the onset of anterior pelvic tilt. Its pooled sample includes children.
- **Camera-based limits:** MediaPipe angles are 2D/pseudo-3D projections. Pelvic tilt and rotation contaminate apparent hip ROM, so treat the goniometric values as soft limits.
- **Populations:** ANSUR II is US military, which is fitter and younger than the general population. de Leva is based on small samples (100 M, 15 F) of young athletes.

### Gaps
- **Hip hypermobility threshold:** I found no published threshold. The Beighton score has no hip item, so the CSV has no threshold_hypermobility row.
- **HJC separation:** no population data, as above.
- **Sex/age-stratified ROM:** sex is covered only by the Roaas (M) and Macedo (F) single-sex samples. I found no single source with M/F × age strata for all 6 movements. The Soucie 2011 paper itself has sex/age strata, but only for flexion/extension, and its PMC/PDF was not read. PMC pages were blocked by a captcha.
- **Drillis & Contini stature ratios** (hip width, thigh) could not be read from an accessible copy of Winter, so they are not recorded.
- **AAOS / Boone & Azen values:** I only saw them in Roaas's garbled comparison columns, so they are not recorded.

## Knee (MediaPipe 25 left_knee / 26 right_knee): ROM and shank segment

`knee.csv` has 94 rows: 39 ROM rows and 55 segment rows.

### References

#### ROM
1. **soucie2011**: Soucie JM et al., "Range of motion measurements: reference values and a database for comparison studies," *Haemophilia* 17:500 (2011).
   - I read the CDC dataset description (DS1), not the journal article: https://stacks.cdc.gov/view/cdc/153156/cdc_153156_DS1.pdf
   - Population: n=674 US healthy volunteers aged 2-69. Passive ROM measured with a goniometer, supine.
   - Values: left and right knee flexion and extension (mean, SD, median, min, max).
   - DS1 pools both sexes and all ages. The sex × age tables need the raw `Normal Dataset.xls` or the article's tables, which I could not read.
   - Extension is recorded as a negative number when the knee falls short of 0°. **Hyperextension is a separate variable that DS1 does not summarise.** So extension in DS1 is capped at max = 0, and this source gives **no hyperextension norm**.
2. **hallaceli2014**: Hallaçeli H et al., "Normal hip, knee and ankle range of motion in the Turkish population," *Acta Orthop Traumatol Turc* 2014;48(1):37-42. DOI 10.3944/AOTT.2014.3113. Full text: https://core.ac.uk/download/250034278.pdf
   - Population: n=987 (513 M, 474 F), aged 19-32.
   - Method: universal goniometer, active and passive. Flexion measured prone, extension supine.
   - Values: mean and SD by sex.
   - Flexion: about 132-133° active and about 141-143° passive.
   - Extension: 4.9-5.8° active and 7.0-8.0° passive. The sign convention is not stated; these are most plausibly hyperextension past 0°, but that is unconfirmed.
   - The male passive-flexion SD is printed as 35.18. That is almost certainly a typo, and it is flagged in the CSV.
3. **roaas1982** (secondary only): Roaas & Andersson 1982, Acta Orthop Scand. Passive flexion of 143° in Swedish men aged 30-40, as quoted in Hallaçeli 2014. I did not read the primary.
4. **beighton1973**: Beighton P, Solomon L, Soskolne CL, "Articular mobility in an African population," *Ann Rheum Dis* 1973;32:413-418. DOI 10.1136/ard.32.5.413. Full text: https://dupuytrens.org/DupPDFs/1973_Beighton.pdf
   - p. 414: "Hyperextension of the knee joint beyond 10°" scores 1 point per side.
   - The paper sets no explicit cut-off for the total score; 0-2 was the normal range in adult Tswana.
   - The scan's OCR prints "100"; the Fig. 4 caption shows the value is 10°.
5. **litfl_beighton** (secondary): https://litfl.com/beighton-score/. Confirms "Knee extension >10°" and an adult cut-off of 4 or more out of 9 for generalised joint hypermobility (GJH).
6. **knee2018_recurvatum**: *Knee* 2018;25(1):167-176. DOI 10.1016/j.knee.2017.10.008. Abstract only: https://pubmed.ncbi.nlm.nih.gov/29325837/
   - Operational definition: "hyperextension of ≥5° (genu recurvatum)" in osteoarthritic knees having total knee arthroplasty (TKA), measured by navigation.
   - This is a clinical cohort, not a healthy population.
   - Radiopaedia (https://radiopaedia.org/articles/genu-recurvatum) defines genu recurvatum only qualitatively, as "extension beyond neutral (i.e. hyperextension)", with no degree threshold. That definition is not in the CSV.

#### Segment (25-27 / 26-28, shank)
1. **ansur2_2014**: Gordon CC et al., *2012 Anthropometric Survey of U.S. Army Personnel*, NATICK/TR-15/007 (2014): https://apps.dtic.mil/sti/pdfs/ADA611869.pdf
   - Sample: n=1986 F and 4082 M.
   - Values: mean, SD, min, max and percentiles for:
     - Tibiale Height (pp. 205-206)
     - Lateral Femoral Epicondyle Height (pp. 159-160)
     - Knee Height, Midpatella (pp. 155-156)
     - Lateral Malleolus Height (pp. 161-162)
   - All are standing heights above the floor, in cm.
2. **deleva1996**: de Leva P, *J Biomech* 1996;29(9):1223-1230: https://ebm.ufabc.edu.br/wp-content/uploads/2013/12/Leva-1996.pdf
   - Table 4 gives the adjusted shank lengths (F / M):
     - knee joint centre to lateral malleolus (KJC-LMAL): 432.3 / 434.0 mm
     - knee joint centre to ankle joint centre (KJC-AJC): 438.6 / 440.3 mm
     - knee joint centre to sphyrion (KJC-SPHY): 426.0 / 427.7 mm
   - Table 1 gives the original Zatsiorsky **tibiale-sphyrion**: 393.8 / 393.4 mm.
   - Sample: Russian PE students, n=15 F (mean age about 19) and 100 M (about 24). Mean statures 173.5 cm and 174.1 cm.
   - It gives means only, with no SD. I left the DOI blank because I did not verify it in this session.

### Edge mapping
- **MediaPipe 25→27 (knee→ankle)** approximates **knee joint centre to ankle joint centre**.
- The best literal match is de Leva KJC-AJC (about 439-440 mm). KJC-LMAL is close (about 432-434 mm).
- Tibiale-sphyrion (about 394 mm) is systematically **shorter**. Tibiale is the medial tibial plateau rim, below the joint centre, and sphyrion is the tip of the medial malleolus, below the ankle centre.
- MediaPipe's knee landmark is a learned "knee" point near the joint centre and patella, and its ankle landmark is near the malleoli. Expect a few cm of offset and frame-to-frame jitter. Treat it as closer to KJC-AJC than to tibiale-sphyrion.
- ANSUR II gives no shank length, only floor heights. A shank proxy is (knee landmark height) − (Lateral Malleolus Height), using either Lateral Femoral Epicondyle Height or Knee Height, Midpatella as the knee landmark. The SD of that difference **cannot** be derived from the summary tables because the two heights are correlated; use the raw ANSUR II CSVs (linked from https://www.openlab.psu.edu/ansur2/).
- Rough arithmetic on the means (mine, not stated by any source): epicondyle − malleolus ≈ 40.3 cm (F) and 41.9 cm (M). Tibiale − malleolus ≈ 37.5 cm (F) and 39.5 cm (M).

### Caveats
- **Measurement position changes knee flexion.** CDC measured supine with the hip flexed (about 140°). Hallaçeli measured prone with the hip extended (about 133° active), where rectus femoris tension limits flexion. Passive values run about 8-10° above active.
- In upright pose video, functional knee flexion during gait is much smaller than these maximal values. Deep squat approaches the passive maximum.
- The populations are not representative. ANSUR II is US military. de Leva's sample is young Russian PE students, with only 15 women. Hallaçeli is young Turkish adults. CDC DS1 pools ages 2-69 and both sexes.
- **Hyperextension:**
  - No healthy-population hyperextension mean is verified from a source that clearly separates hyperextension (Hallaçeli's extension values are probably that, but the sign convention is unconfirmed).
  - Thresholds: Beighton scores >10° (primary source read). Genu recurvatum has an operational cut-off of ≥5° (OA/TKA cohort, abstract only).
  - A practical flag for the sandbox: extension beyond 0° is physiological up to about 5-10°; beyond 10° counts as hypermobile under Beighton.

### Gaps
- **Tibial rotation:** no numeric reference found or read. This is a gap.
- **Soucie 2011, sex and age split:** not obtained; DS1 only gives pooled values.
- **McKay 2017 (1000 Norms, PMC5200854):** the paper was confirmed, but its Table 2 is an image, so no knee values were extracted.
- **Hyperextension norm:** no healthy-population mean with an explicit sign convention.
- **Drillis & Contini stature ratio for the shank** (via Winter): not verified. Searches found only secondary mentions without the knee-ankle number, so no `ratio_of_stature` row is included.
- **Genu recurvatum:** only one sourced numeric definition (≥5°, from a clinical cohort). Loudon et al. 1998 (JOSPT 27:361) could not be fetched.
- **PMC:** table pages were intermittently blocked by a reCAPTCHA, which prevented reading several secondary tables.

## Ankle (MediaPipe 27/28): ROM and ankle-heel segment

### References
1. **soucie2011**: Soucie JM et al. Range of motion measurements: reference values and a database for comparison studies. *Haemophilia* 2011;17:500. Values come from the CDC Joint ROM Study page: https://archive.cdc.gov/www_cdc_gov/ncbddd/jointrom/index.html
   - Gives dorsiflexion and plantarflexion as mean and 95% CI, split by sex and age (2-8, 9-19, 20-44, 45-69). Only the adult strata were recorded.
   - The page shows no units and no n per stratum. I did not verify the DOI, so that field is blank.
2. **soucie_cdc_ds2010**: CDC Public Use Dataset for Normal Joint ROM, data description, https://stacks.cdc.gov/view/cdc/153156/cdc_153156_DS1.pdf
   - Gives L/R dorsiflexion and plantarflexion as mean and SD, n=674, all ages 2-69 pooled. This pool includes children, so it is not an adult norm.
   - Also gives the method: passive goniometry, sitting or supine, knee flexed at least 30°. Start position is foot and shin at a right angle.
3. **roaas1982**: Roaas A, Andersson GBJ. *Acta Orthop Scand* 1982;53(2):205-208, doi:10.3109/17453678208992202, https://actaorthop.org/actao/article/view/28654
   - 96 Swedish men aged 30-40. Passive goniometry (AAOS 1965 technique), supine, knee about 45° flexed.
   - Gives L/R mean and SD plus range for dorsiflexion, plantarflexion, valgus/eversion and varus/inversion.
   - The OCR of Table I is scrambled. The Boone & Azen comparison column printed in the same table could not be matched to movements reliably, so I did not record it.
4. **baumbach2014**: Baumbach SF et al. The influence of knee position on ankle dorsiflexion. *BMC Musculoskelet Disord* 2014;15:246, doi:10.1186/1471-2474-15-246, https://link.springer.com/10.1186/1471-2474-15-246
   - n=20 (50% F), aged 18-40. Gives dorsiflexion with the knee straight and at 75° flexion, both non-weightbearing and weightbearing, as mean, SD, 95% CI and range.
   - Also gives the dorsiflexion gain from knee extension to 20° flexion: 15±6° non-weightbearing, 13±5° weightbearing.
   - Flexing the knee beyond 20° adds at most about 1°. The paper reports no sex difference.
5. **chan2019**: Chan O et al. Gastrocnemius tightness: a population based observational study. *Foot Ankle Surg* 2019;25(4):517-522, doi:10.1016/j.fas.2018.04.002, https://pubmed.ncbi.nlm.nih.gov/30321953/
   - Abstract only. n=400 (800 limbs), weightbearing lunge measured with an inclinometer.
   - Knee-flexed minus knee-extended difference: 6.04±3.49°. Absolute dorsiflexion range 8-52°.
6. **ansur2_2014**: Gordon CC et al. 2012 ANSUR II, NATICK/TR-15/007 (2014), https://apps.dtic.mil/sti/pdfs/ADA611869.pdf
   - Lateral Malleolus Height (dimension 59, pp. 161-162). F n=1986, M n=4082, in cm.
   - Gives mean, SD, min, max, and percentiles 1, 5, 50, 95 and 99.
7. **ansur1988_1989**: Gordon CC et al. 1988 ANSUR Summary Statistics Interim Report, NATICK/TR-89/027 (1989), https://apps.dtic.mil/sti/pdfs/ADA209600.pdf
   - Lateral Malleolus Height (measurement 75, p. 121). F n=2208, M n=1774, with the same statistics as ANSUR II.

### ROM summary (deg)
| Movement | soucie2011, 20-44 F / M | roaas1982, men 30-40 | baumbach2014 |
|---|---|---|---|
| Dorsiflexion, knee bent | 13.8 / 12.7 | 15.3±5.8 | 20±9 (non-weightbearing, knee 75°) |
| Dorsiflexion, knee straight | — | — | 4±7 (non-weightbearing); 25±6 (weightbearing) |
| Plantarflexion | 62.1 / 54.6 | 39.6-39.7 (SD 7.5-7.7) | — |
| Inversion / eversion | — | 27.7 / 27.6-27.9 | — |

- Dorsiflexion falls with age (Soucie 45-69: 11.6 F / 11.9 M).
- Plantarflexion differs a lot between sources (Soucie about 50-62 vs Roaas about 40). Each study measured it differently, so don't merge them as one norm.

### Edge mapping
- MediaPipe ankle (27/28) sits roughly at the malleolar level, near the ankle joint centre. MediaPipe heel (29/30) is at the posterior-inferior calcaneus, near the floor.
- **The ankle-heel edge is oblique.** It has:
  - a vertical part, about lateral malleolus height (floor to lateral malleolus), and
  - a horizontal part, the distance from the malleolus back to the posterior heel.
- **I matched lateral malleolus height (ANSUR).** Mean is 6.3-7.3 cm (2012) and 6.1-6.7 cm (1988). This is only the vertical part, so it underestimates the 3D edge length.
- Two further offsets:
  - ANSUR measures to the skin landmark on the most lateral point of the malleolus, while MediaPipe's ankle point is more central.
  - The heel point is a few mm above the floor.

### Gaps
- **Sphyrion height:** not found in any source I fetched.
- **Malleolus-to-posterior-heel horizontal distance:** no source found. Foot-scan papers either did not report it or I could not reach them.
- **Inversion/eversion:** only one verified primary source (Roaas, men only). Boone & Azen values could not be matched to movements reliably.
- **Knee-straight dorsiflexion:** only one primary source with absolute values (Baumbach, n=20). Chan 2019 gives only the knee-bent vs straight difference (abstract).
- **Hypermobility threshold:** none found for the ankle. Beighton does not include it.
- **Unreachable pages:** PMC and Europe PMC pages could not be read (captcha or rate limit). The Springer JFAR foot-shape paper also failed, and so did the Duke repository.
- **Not checked:** the NASA Source Book ch. 6 ROM tables. The PDF at the SPEC URL is the annotated bibliography volume, not the data tables.

## Heel (MediaPipe 29/30): hindfoot inversion/eversion ROM and heel–foot_index segment

### References
ROM
- **roaas1982**: Roaas A, Andersson GBJ. Normal range of motion of the hip, knee and ankle joints in male subjects, 30–40 years of age. Acta Orthop Scand 1982;53:205–208. https://actaorthop.org/actao/article/download/28654/33535/82106. 96 Gothenburg men aged 30–40, passive goniometry using the AAOS 1965 technique. Foot valgus (eversion) and varus (inversion) are given as mean (SD) per side in Table I, and the text gives a range of 15–50° with a mean of 27.7° for both. The OCR of Table I is garbled, so the left-column values are uncertain. The values in the text are solid.
- **kim2025**: Kim Y-K et al. Which Measuring Method Is Better for Reflecting Subtalar Joint Stiffness? J Clin Med 2025;14(6):1887. doi:10.3390/jcm14061887. https://www.mdpi.com/2077-0383/14/6/1887. 50 healthy adults (mean age 23.2), isolated subtalar inversion/eversion by goniometer. Means and ranges are given for two methods: AMA (inversion 18.3°, eversion 9.8°) and modified McBride (inversion 29.3°, eversion 11.8°). No SD, no sex split.
- **milgrom1985** (abstract only): Milgrom C et al. Foot Ankle 1985;6(3):143–145. doi:10.1177/107110078500600304. https://cris.bgu.ac.il/en/publications/the-normal-range-of-subtalar-inversion-and-eversion-in-young-male/. 272 males aged 18–20. Mean subtalar inversion was 32°, or 22° with the ankle dorsiflexed. The abstract gives no eversion number.
- **Secondary only:**
  - Boone & Azen 1979 (JBJS Am 61:756). The numbers come from the comparison column in Roaas Table I: 19.2 (4.9) and 36.2 (4.2). I assigned them to eversion and inversion by row order, which is uncertain.
  - McMaster 1976, as quoted by Kim 2025: inversion 25°, eversion 5°.

Segment (29,31)/(30,32)
- **ansur2_2014**: Gordon CC et al. 2012 Anthropometric Survey of U.S. Army Personnel. NATICK/TR-15/007. https://apps.dtic.mil/sti/pdfs/ADA611869.pdf, p.116. Foot length, standing, measured with a Brannock device to the longest toe:
  - Men (n=4082): 27.12 ± 1.31 cm
  - Women (n=1986): 24.63 ± 1.24 cm
  - Min/max and P1/5/50/95/99 are recorded.
- **deleva1996**: de Leva P. J Biomech 1996;29:1223–1230. https://ebm.ufabc.edu.br/wp-content/uploads/2013/12/Leva-1996.pdf, Table 1. Foot length is pternion to acropodion:
  - Men (n=100, mean age 24): 258.1 mm
  - Women (n=15, mean age 19): 228.3 mm
  - Means only. The data are Zatsiorsky's.
- **lee2014**: Lee YC, Lin G, Wang MJJ. J Foot Ankle Res 2014;7:44. doi:10.1186/s13047-014-0044-7. Table 3. 130 Taiwanese students aged 18–30, pternion to the longest toe tip. Both sexes are pooled:
  - 3D scan: 249.3 ± 15.7 mm
  - Caliper: 247.7 ± 15.7 mm
  - The text says men are about 22.4 mm longer than women.
- Not in the CSV, because a mode is not an allowed value_type: Jurca et al. 2019, Sci Rep 9:19155 (doi:10.1038/s41598-019-55432-z), 1.2M scans. The modal foot length was 270 mm for men and 245 mm for women in North America and Europe, and 255 mm and 235 mm in Asia. Foot length there is a bounding box, not a landmark distance. No mean or SD is given.

### Edge mapping
- **heel–foot_index → foot length (pternion–acropodion).**
  - MediaPipe "heel" sits roughly at the posterior calcaneus, but usually not at the outer skin pternion.
  - "foot_index" is a toe-region point that the model card describes as the tip of the big/2nd toe area. In practice it often lands short of the true acropodion, nearer the toe base or tip depending on the shoe.
  - Expect the MediaPipe distance to be shorter than foot length, by an amount of order 1–3 cm. This is unsourced and needs empirical checking.
  - Shoes change the result: in shoes the landmarks track the shoe outline, which is longer.
  - Projection in 2D also shortens the foot unless it is parallel to the image plane.
- **Heel ROM.** Inversion/eversion of the calcaneus is a frontal-plane rotation about the subtalar axis.
  - MediaPipe has no landmark on the posterior calcaneal bisector or the lower leg midline. Hindfoot inversion/eversion can only be approximated from the ankle–heel–foot_index geometry, viewed from behind or in 3D world coordinates. Precision will be poor compared with the 5–15° size of the movement.

### Caveats
- The definition of the movement varies between sources. Roaas reports whole-foot varus/valgus (subtalar plus midfoot) at about 28° each. The isolated subtalar studies report much smaller values, especially for eversion: Kim found AMA eversion of about 10° and McMaster quotes 5°. The method used to measure changes inversion by 10° or more: Milgrom found 32° vs 22° depending on ankle position, and Kim found 18° vs 29° between the two methods.
- None of the ROM sources splits by sex or by age. Roaas and Milgrom are male only.
- ANSUR II is a military sample measured weight-bearing. de Leva has a small female sample and no SD.

### Gaps
- **No sex-split civilian foot length with mean/SD was verified.** Lee 2014 is pooled. PMC pages (e.g. PMC5845135) were blocked by reCAPTCHA. Drillis & Contini's ratio of foot length to stature could not be verified from a fetchable source.
- **No primary text was read for AAOS (Greene & Heckman), the AMA Guides, the NASA Source Book or Boone & Azen for hindfoot values.** The NASA 1978 PDF chunk I read had no foot inversion/eversion values. Boone & Azen is secondary only, and its row mapping is uncertain.
- **No published hypermobility threshold for subtalar inversion/eversion was found.** There are no threshold_hypermobility rows.
- **The Roaas, Boone & Azen and de Leva DOIs are left blank** because I did not verify them.
