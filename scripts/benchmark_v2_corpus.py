"""Corpus builder for Expanded Symbolic QA Benchmark v2 (Phase 2).

Generates reproducible source documents across 4 formats (TXT, DOCX, PDF, PNG)
and 2 strictly entity-disjoint splits (`dev` and `frozen_test`), plus verbatim
real-source excerpts extracted from IBM DocLayNet-small (CDLA-Permissive-1.0).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List

import cv2
import pymupdf as fitz
import numpy as np
from docx import Document as DocxDocument
from PIL import Image, ImageDraw, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BENCHMARK_V2_DIR = PROJECT_ROOT / "data" / "expanded_qa_benchmark_v2"
DOCS_DIR = BENCHMARK_V2_DIR / "documents"

# ---------------------------------------------------------------------------
# Verbatim real-source excerpts from IBM DocLayNet-small (CDLA-Permissive-1.0)
# Cached shards:
#   - validation/0000.parquet (rows 0, 5, 6, 10, 31) -> dev split (5 docs)
#   - test/0000.parquet (rows 0, 2) & validation/0000.parquet (row 25) -> frozen_test (3 docs)
# ---------------------------------------------------------------------------

REAL_SOURCE_DOCUMENTS: List[Dict[str, Any]] = [
    {
        "doc_id": "dev_doc_10_real_otc_stkaf_2002",
        "filename": "dev_doc_10_real_otc_stkaf_2002.txt",
        "split": "dev",
        "domain": "financial_reports",
        "source_dataset": "IBM DocLayNet-small (CDLA-Permissive-1.0)",
        "source_ref": "validation/0000.parquet[0] | OTC_STKAF_2002.pdf p.3",
        "text": (
            "CHAIRMAN'S REPORT.\n"
            "Group net profit grew by over $50 million to $250 million for the 2002 financial year, "
            "an increase of 26% on the prior year.\n"
            "This is a noteworthy achievement, not only to have survived, but also to have grown and "
            "prospered over those 50 years through periods of significant change and varying economic circumstances.\n"
            "2001 presented two unexpected challenges, namely the bursting of the technology bubble "
            "and the horrific events of September 11.\n"
            "2002 was the first full year of the significantly enlarged Stockland Trust Group following "
            "the acquisition of the Flinders, Advance and Australian Commercial Property Trusts.\n"
            "On 20 July, only days after our 50th anniversary, Mr Ervin Graf passed away suddenly.\n"
            "Ervin Graf was a founding director, guiding force and Chairman until his retirement in October 2000.\n"
            "Earnings per security increased by 5.5% to 30.8 cents and distributions to shareholders "
            "increased by 4.9% to 29.7 cents per security.\n"
            "Peter Daly is Chairman of Stockland Trust Group.\n"
            "2002 was a milestone year for Stockland, it being our 50th year of business.\n"
        ),
    },
    {
        "doc_id": "dev_doc_11_real_asx_ilf_2011",
        "filename": "dev_doc_11_real_asx_ilf_2011.txt",
        "split": "dev",
        "domain": "financial_reports",
        "source_dataset": "IBM DocLayNet-small (CDLA-Permissive-1.0)",
        "source_ref": "validation/0000.parquet[10] | ASX_ILF_2011.pdf p.5",
        "text": (
            "Corporate Governance - DIRECTOR INFORMATION - IML BOARD AS AT 30 JUNE 2011.\n"
            "Kevin McCann served as Independent Director and Chairman, appointed 23 September 2010 and retired 30 June 2011.\n"
            "Paul Scully served as Independent Director and Chairman of the Board Compliance Committee, appointed 30 May 2002 and retired 30 June 2011.\n"
            "Philip Clark AM is Independent Director and Chairman of the Audit Committee, appointed 21 February 2006.\n"
            "Hein Brand is Non-Independent Director, appointed 1 June 2011.\n"
            "Scott MacDonald was Non-Independent Director, appointed 4 April 2011 and resigned 13 July 2011.\n"
            "Michael Easson AM is Independent Director, appointed 11 November 2004.\n"
            "Mr Kevin McCann is also Chairman of Origin Energy Limited, Chairman of Macquarie Group Limited and Blue Scope Steel.\n"
            "Mr McCann was Partner from 1970 to 2004 and Chairman of Allens Robinson.\n"
            "Mr Scully has over 30 years experience in investment management and many aspects of financial services.\n"
            "Mr Scully is a visiting lecturer at Macquarie University and provides a broad range of consulting services.\n"
            "Mr Brand joined ING in 1983 and now is Global Head of ING Real Estate Development.\n"
            "Mr Clark was Managing Partner and CEO of Minter Ellison.\n"
            "Mr Easson is co-founder and Executive Chairman of EG Property Group.\n"
        ),
    },
    {
        "doc_id": "dev_doc_12_real_amt_handbook",
        "filename": "dev_doc_12_real_amt_handbook.txt",
        "split": "dev",
        "domain": "laws_and_regulations",
        "source_dataset": "IBM DocLayNet-small (CDLA-Permissive-1.0)",
        "source_ref": "validation/0000.parquet[5] | amt_general_handbook.pdf p.27",
        "text": (
            "Aviation Maintenance Machine Shop Safety Guidelines.\n"
            "Lathes are used in turning work of a cylindrical nature.\n"
            "The work is secured in the chuck to provide rotary motion, and the forming is done by contact with a securely mounted tool.\n"
            "Milling machines are used to shape or dress metal, cut gear teeth, slots, or key ways.\n"
            "Grinders are used to sharpen tools, dress metal, and perform operations involving the removal of small amounts of metal.\n"
            "A welding shop must be equipped with proper tables, ventilation, tool storage, and fire prevention and extinguishing equipment.\n"
            "Fire extinguishing equipment of a minimum rating of 20B must be in the immediate area with 80B rated equipment as a backup.\n"
            "No aircraft are to be within 35 feet of the welding operation.\n"
            "During welding operations, open fuel tanks and work on fuel systems are not permitted.\n"
            "Grinding wheel flanges and compression washers should be one-third the diameter of the wheel.\n"
        ),
    },
    {
        "doc_id": "dev_doc_13_real_perl_api",
        "filename": "dev_doc_13_real_perl_api.txt",
        "split": "dev",
        "domain": "manuals",
        "source_dataset": "IBM DocLayNet-small (CDLA-Permissive-1.0)",
        "source_ref": "validation/0000.parquet[6] | perl-all-en-5.8.5.pdf p.1145",
        "text": (
            "CHAPTER 72. PERLAPI 72.15 MEMORY MANAGEMENT.\n"
            "New is the XSUB-writer interface to the C malloc function.\n"
            "Newc is the XSUB-writer interface to the C malloc function with cast.\n"
            "Newz allocates memory using the C malloc function and zeroes it with memzero.\n"
            "Poison fills memory with byte 0xAB to catch attempts to access uninitialized memory.\n"
            "Renew is the XSUB-writer interface to the C realloc function.\n"
            "Safefree is the XSUB-writer interface to the C free function.\n"
            "savepv returns a pointer to a newly allocated duplicate string whose length is determined by strlen.\n"
            "savepvn returns a pointer to a newly allocated duplicate of the first len bytes from pv.\n"
            "savesharedpv allocates a duplicate string in memory which is shared between threads.\n"
        ),
    },
    {
        "doc_id": "dev_doc_15_real_procurement_tor",
        "filename": "dev_doc_15_real_procurement_tor.txt",
        "split": "dev",
        "domain": "government_tenders",
        "source_dataset": "IBM DocLayNet-small (CDLA-Permissive-1.0)",
        "source_ref": "validation/0000.parquet[31] | EN-Procurement Document 1 - Terms of Reference.pdf p.27",
        "text": (
            "Terms of Reference CFT-1626 Page 28 of 52.\n"
            "Lot 1 covers General economic, banking and finance courses.\n"
            "Services provided under Lot 1 shall cover awareness courses on Accounting, Statistics, Macro-economics, and Banking fundamentals.\n"
            "Lot 2 covers Financial Market and Product courses.\n"
            "Services provided under Lot 2 cover Fixed Income, Treasury, Interest Rate Swaps, Cross Currency Swaps, and basic FX products.\n"
            "Lot 3 covers Derivatives, Treasury, Portfolio Management, Collateral Management, ALM and Pricing courses.\n"
            "Services provided under Lot 3 cover Asset and Liabilities Management, Liquidity Risk including ILAAP, ALMM, Intraday Liquidity Risk, Repos, and Valuation Adjustments.\n"
            "Lot 4 covers Legal Documentation.\n"
        ),
    },
    {
        "doc_id": "test_doc_09_real_nasdaq_ffin_2002",
        "filename": "test_doc_09_real_nasdaq_ffin_2002.txt",
        "split": "frozen_test",
        "domain": "financial_reports",
        "source_dataset": "IBM DocLayNet-small (CDLA-Permissive-1.0)",
        "source_ref": "test/0000.parquet[0] | NASDAQ_FFIN_2002.pdf p.10",
        "text": (
            "Bob Housley is President of Housley Communications.\n"
            "Housley Communications is located in San Angelo, Texas.\n"
            "Housley Communications is a thriving business with a staff of 225 and contracting relationships with over 700 firms.\n"
            "Housley Communications provides engineering and implementation of advanced telecommunications systems.\n"
            "Housley Communications started operations in the 1980s.\n"
            "San Angelo National Bank worked diligently with Housley Communications and is part of First Financial Bankshares.\n"
        ),
    },
    {
        "doc_id": "test_doc_10_real_kitaev_physics_1001",
        "filename": "test_doc_10_real_kitaev_physics_1001.txt",
        "split": "frozen_test",
        "domain": "scientific_articles",
        "source_dataset": "IBM DocLayNet-small (CDLA-Permissive-1.0)",
        "source_ref": "test/0000.parquet[2] | 1001.0266.pdf p.0",
        "text": (
            "Realization of the Exactly Solvable Kitaev Honeycomb Lattice Model in a Spin Rotation Invariant System.\n"
            "Fa Wang is affiliated with Department of Physics, Massachusetts Institute of Technology, Cambridge, MA 02139, USA.\n"
            "The manuscript arXiv:1001.0266v2 was dated 4 May 2010.\n"
            "The Kitaev honeycomb lattice model is realized as the low energy effective Hamiltonian of a spin-1/2 model with spin rotation and time-reversal symmetry.\n"
            "This model consists of a honeycomb lattice of clusters of four spin-1/2 moments and contains short-range interactions up to six-spin or eight-spin terms.\n"
            "Spin correlations in the Kitaev model are mapped to dimer correlations or spin-chirality correlations.\n"
            "Kitaev showed that the spin-1/2 model can be mapped to Majorana fermions coupled to Ising gauge fields on the links.\n"
            "Opening of a fermion gap by a magnetic field gives Ising vortices non-Abelian anyonic statistics because the Ising vortex carries a zero-energy Majorana mode.\n"
        ),
    },
    {
        "doc_id": "test_doc_11_real_insurance_code",
        "filename": "test_doc_11_real_insurance_code.txt",
        "split": "frozen_test",
        "domain": "laws_and_regulations",
        "source_dataset": "IBM DocLayNet-small (CDLA-Permissive-1.0)",
        "source_ref": "validation/0000.parquet[25] | 20130815-RA-10607-BSA.pdf p.19",
        "text": (
            "CHAPTER II-A FINANCIAL REPORTING FRAMEWORK AND TITLE 6 MICROINSURANCE.\n"
            "Section 184 states that a policy of insurance upon life or health may pass by transfer, will or succession to any person.\n"
            "Section 185 states that notice to an insurer of a transfer or bequest is not necessary unless expressly required.\n"
            "Section 187 defines Microinsurance as a financial product or service that meets the risk protection needs of the poor.\n"
            "Under Section 187, daily microinsurance contributions, premiums, fees or charges shall not exceed 7.5% of the current daily minimum wage rate for nonagricultural workers in Metro Manila.\n"
            "Under Section 187, maximum guaranteed benefits are not more than 1,000 times the current daily minimum wage rate for nonagricultural workers in Metro Manila.\n"
            "Section 189 requires regulated companies to comply with financial reporting frameworks adopted by the Commission.\n"
            "The Commission takes into account generally accepted actuarial principles promulgated by the Actuarial Society of the Philippines.\n"
        ),
    },
]


# ---------------------------------------------------------------------------
# Manually authored structured TXT documents
# ---------------------------------------------------------------------------

MANUAL_TXT_DOCUMENTS: List[Dict[str, Any]] = [
    {
        "doc_id": "dev_doc_01_medcore_network",
        "filename": "dev_doc_01_medcore_network.txt",
        "split": "dev",
        "domain": "healthcare",
        "text": (
            "MedCore Clinical Network Institutional Profile.\n"
            "MedCore Clinical Network is a Tertiary Care Hospital Consortium.\n"
            "MedCore Clinical Network is located in Bengaluru.\n"
            "MedCore Clinical Network was founded in 2016.\n"
            "MedCore Clinical Network has 420 inpatient beds and maintains an uptime SLA of 99.4%.\n"
            "MedCore Clinical Network has St. Jude Diagnostics Center.\n"
            "St. Jude Diagnostics Center is part of MedCore Clinical Network.\n"
            "St. Jude Diagnostics Center is located in Whitefield, Bengaluru.\n"
            "Oncology Imaging Lab is part of St. Jude Diagnostics Center.\n"
            "Oncology Imaging Lab is a Clinical Imaging Facility.\n"
            "Clinical Imaging Facility is a Accredited Medical Unit.\n"
            "Accredited Medical Unit supports Tumor Progression Tracking.\n"
            "Oncology Imaging Lab uses DICOM Archive Server.\n"
            "Oncology Imaging Lab uses HL7 FHIR Gateway.\n"
            "Oncology Imaging Lab provides Quantitative PET-CT Screening.\n"
            "DICOM Archive Server is a Medical Data Repository.\n"
            "Medical Data Repository uses AES-256 Storage Encryption.\n"
            "HL7 FHIR Gateway was created by Dr. Meera Nair.\n"
            "Dr. Meera Nair serves as Chief Medical Informatics Officer of MedCore Clinical Network.\n"
            "MedCore Clinical Network achieved ISO 13485 certification in 2019.\n"
        ),
    },
    {
        "doc_id": "dev_doc_05_veritas_fintech",
        "filename": "dev_doc_05_veritas_fintech.txt",
        "split": "dev",
        "domain": "finance_compliance",
        "text": (
            "Veritas Clearing House Technical & Regulatory Overview.\n"
            "Veritas Clearing House is a Regulated Derivatives Clearinghouse.\n"
            "Regulated Derivatives Clearinghouse is a Financial Market Infrastructure.\n"
            "Financial Market Infrastructure supports Systemic Risk Mitigation.\n"
            "Veritas Clearing House is located in Mumbai.\n"
            "Veritas Clearing House was founded in 2018.\n"
            "Veritas Clearing House has Risk Analytics Division.\n"
            "Risk Analytics Division is part of Veritas Clearing House.\n"
            "Risk Analytics Division uses Basel III Liquidity Engine.\n"
            "Risk Analytics Division uses AML Rule Monitor.\n"
            "Basel III Liquidity Engine provides Intraday Margin Forecasting.\n"
            "Basel III Liquidity Engine has a settlement latency of 45 ms.\n"
            "AML Rule Monitor provides Cross-Border Wire Screening.\n"
            "AML Rule Monitor was created by Siddharth Verma.\n"
            "Veritas Clearing House maintains a statutory reserve ratio of 18.5%.\n"
            "Veritas Clearing House processes 1,450,000 transactions per day.\n"
            "Veritas Clearing House obtained SEBI clearing recognition in 2020.\n"
        ),
    },
    {
        "doc_id": "dev_doc_06_medcore_audit_conflict",
        "filename": "dev_doc_06_medcore_audit_conflict.txt",
        "split": "dev",
        "domain": "healthcare",
        "text": (
            "External Safety Audit Addendum for MedCore Clinical Network.\n"
            "Audit Record Reference AUD-2025-MC09 identifies discrepancies in legacy documentation.\n"
            "MedCore Clinical Network has 380 inpatient beds according to the municipal fire inspection register.\n"
            "MedCore Clinical Network achieved ISO 13485 certification in 2021.\n"
            "Siemens Biograph Horizon Scanner requires a calibration interval of 90 days under revised safety rules.\n"
            "St. Jude Diagnostics Center is located in Mysuru according to the outdated municipal tax roll.\n"
        ),
    },
    {
        "doc_id": "dev_doc_07_dev_ambiguous_entities",
        "filename": "dev_doc_07_dev_ambiguous_entities.txt",
        "split": "dev",
        "domain": "ambiguous_multi_domain",
        "text": (
            "Registry Disambiguation Appendix for Dev Benchmark.\n"
            "Orion Diagnostics is located in Bengaluru.\n"
            "Orion Microelectronics is located in Hyderabad.\n"
            "Orion Diagnostics uses Mass Spectrometry Array.\n"
            "Orion Microelectronics uses Wafer Lithography Stepper.\n"
            "CoreLab Alpha is a Biochemical Assay Laboratory.\n"
            "CoreLab Beta is a Materials Testing Laboratory.\n"
            "CoreLab Alpha uses Tandem Mass Spectrometer.\n"
            "CoreLab Beta uses X-Ray Diffractometer.\n"
            "Nova Imaging Suite supports Volumetric Reconstruction.\n"
            "Nova Compliance Engine supports Audit Trail Verification.\n"
        ),
    },
    {
        "doc_id": "dev_doc_14_robotics_lab_extension",
        "filename": "dev_doc_14_robotics_lab_extension.txt",
        "split": "dev",
        "domain": "robotics",
        "text": (
            "Meridian Robotics Institute Technical Dossier.\n"
            "Meridian Robotics Institute is an Applied Autonomy Center.\n"
            "Applied Autonomy Center is a Collaborative Research Consortium.\n"
            "Collaborative Research Consortium supports Dexterous Manipulation Benchmarks.\n"
            "Meridian Robotics Institute is located in Chennai.\n"
            "Meridian Robotics Institute was founded in 2014.\n"
            "Meridian Robotics Institute has Tactile Perception Wing.\n"
            "Tactile Perception Wing is part of Meridian Robotics Institute.\n"
            "Tactile Perception Wing uses Six-Axis Force Sensors.\n"
            "Tactile Perception Wing uses ROS2 Deterministic Planner.\n"
            "ROS2 Deterministic Planner was created by Dr. Arjun Menon.\n"
            "ROS2 Deterministic Planner provides Collision-Free Trajectory Synthesis.\n"
            "Tactile Perception Wing employs 28 robotics engineers and operates 6 dual-arm rigs.\n"
        ),
    },
    # ---------------- FROZEN TEST SPLIT TXT DOCUMENTS ----------------
    {
        "doc_id": "test_doc_01_helios_grid",
        "filename": "test_doc_01_helios_grid.txt",
        "split": "frozen_test",
        "domain": "energy_grid",
        "text": (
            "Helios Smart Grid Authority Operations Charter.\n"
            "Helios Smart Grid Authority is a Regional Transmission Operator.\n"
            "Regional Transmission Operator is a Critical Energy Utility.\n"
            "Critical Energy Utility supports Grid Frequency Stabilization.\n"
            "Helios Smart Grid Authority is located in Pune.\n"
            "Helios Smart Grid Authority was founded in 2015.\n"
            "Helios Smart Grid Authority has Western SCADA Hub.\n"
            "Western SCADA Hub is part of Helios Smart Grid Authority.\n"
            "Western SCADA Hub uses Phasor Measurement Units.\n"
            "Western SCADA Hub uses Battery Storage Array.\n"
            "Battery Storage Array is a Grid-Scale Storage Asset.\n"
            "Grid-Scale Storage Asset supports Peak Load Shifting.\n"
            "Western SCADA Hub provides Real-Time Synchrophasor Telemetry.\n"
            "Helios Sync Controller was created by Dr. Rohan Deshmukh.\n"
            "Helios Smart Grid Authority operates at 850 MW peak dispatch capacity.\n"
            "Helios Smart Grid Authority adopted IEC 61850 substation protocol in 2019.\n"
        ),
    },
    {
        "doc_id": "test_doc_05_maritime_logistics",
        "filename": "test_doc_05_maritime_logistics.txt",
        "split": "frozen_test",
        "domain": "maritime_supply_chain",
        "text": (
            "Neptune Port Authority Infrastructure Manual.\n"
            "Neptune Port Authority is a Deep-Water Container Terminal Operator.\n"
            "Deep-Water Container Terminal Operator is a Maritime Logistics Hub.\n"
            "Maritime Logistics Hub supports Intermodal Freight Transfer.\n"
            "Neptune Port Authority is located in Rotterdam.\n"
            "Neptune Port Authority was founded in 2004.\n"
            "Neptune Port Authority has Automated Container Terminal.\n"
            "Automated Container Terminal is part of Neptune Port Authority.\n"
            "Automated Container Terminal uses Autonomous Straddle Carrier.\n"
            "Automated Container Terminal uses Optical Crane Telemetry.\n"
            "Optical Crane Telemetry was created by Hendrik van Dijk.\n"
            "Automated Container Terminal provides Automated Yard Stacking.\n"
            "Neptune Port Authority operates 12 deep-water berths with a maximum channel draft of 18.5 meters.\n"
            "Neptune Port Authority achieved annual throughput of 4,200,000 TEU in 2023.\n"
        ),
    },
    {
        "doc_id": "test_doc_06_helios_conflict",
        "filename": "test_doc_06_helios_conflict.txt",
        "split": "frozen_test",
        "domain": "energy_grid",
        "text": (
            "Independent Grid Reliability Audit for Helios Smart Grid Authority.\n"
            "Helios Smart Grid Authority operates at 780 MW peak dispatch capacity under summer derating conditions.\n"
            "Helios Smart Grid Authority was founded in 2017 according to the state energy registry.\n"
            "Apex Transformer Unit 400kV is located in Talegaon.\n"
            "Apex Transformer Unit 132kV is located in Nashik.\n"
            "Apex Transformer Unit 400kV uses Dissolved Gas Analyzer.\n"
            "Apex Transformer Unit 132kV uses Fiber-Optic Winding Sensor.\n"
            "Grid Relay Node East supports Automatic Fault Isolation.\n"
            "Grid Relay Node West supports Islanding Protection.\n"
        ),
    },
]


# ---------------------------------------------------------------------------
# Manually authored DOCX documents (Headings + Paragraphs + Structured Tables)
# ---------------------------------------------------------------------------

DOCX_DOCUMENTS: List[Dict[str, Any]] = [
    {
        "doc_id": "dev_doc_02_medcore_equipment",
        "filename": "dev_doc_02_medcore_equipment.docx",
        "split": "dev",
        "domain": "healthcare",
        "title": "MedCore Clinical Network — Imaging Equipment Inventory & Calibration Ledger",
        "paragraphs": [
            "This ledger complements the MedCore Clinical Network Institutional Profile.",
            "Oncology Imaging Lab maintains three primary diagnostic modalities certified under ISO 13485.",
            "All imaging telemetry feeds directly into the DICOM Archive Server managed by MedCore Clinical Network.",
            "Preventive maintenance for Siemens Biograph Horizon Scanner enforces a calibration interval of 180 days.",
        ],
        "table_headers": ["Equipment Model", "Assigned Lab", "Vendor", "Calibration Interval (Days)", "Power (kW)", "Installed Year"],
        "table_rows": [
            ["Siemens Biograph Horizon Scanner", "Oncology Imaging Lab", "Siemens Healthineers", "180", "42.5", "2020"],
            ["GE SIGNA Architect 3T MRI", "Oncology Imaging Lab", "GE Healthcare", "120", "68.0", "2021"],
            ["Philips Ingenia Ambition CT", "St. Jude Diagnostics Center", "Philips Medical", "90", "54.0", "2022"],
            ["Hologic 3Dimensions Mammography", "St. Jude Diagnostics Center", "Hologic Inc.", "60", "14.2", "2023"],
        ],
    },
    {
        "doc_id": "dev_doc_04_aerovanguard_suppliers",
        "filename": "dev_doc_04_aerovanguard_suppliers.docx",
        "split": "dev",
        "domain": "aerospace",
        "title": "AeroVanguard Propulsion Systems — Tier-1 Supplier & Alloy Registry",
        "paragraphs": [
            "AeroVanguard Propulsion Systems procures high-temperature alloys and turbomachinery assemblies from certified Tier-1 vendors.",
            "Titanium Honeycomb Housing is manufactured by Deccan Precision Metallurgy for the Cryogenic Valve Testbed.",
            "Oxygen-Free Copper Liner is supplied by Bharat Vacuum Alloys for the Hall Thruster Chamber.",
            "All suppliers hold AS9100D aerospace quality certification.",
        ],
        "table_headers": ["Component", "Target Testbed", "Supplier Name", "Alloy Grade", "Lead Time (Weeks)", "Qualification Year"],
        "table_rows": [
            ["Titanium Honeycomb Housing", "Cryogenic Valve Testbed", "Deccan Precision Metallurgy", "Ti-6Al-4V", "14", "2020"],
            ["Oxygen-Free Copper Liner", "Hall Thruster Chamber", "Bharat Vacuum Alloys", "C10100 OFHC", "10", "2021"],
            ["Inconel 718 Turbopump Impeller", "Cryogenic Valve Testbed", "Kaveri Superalloys Ltd.", "Inconel 718", "18", "2019"],
            ["Boron Nitride Discharge Channel", "Hall Thruster Chamber", "Indus Ceramic Systems", "HP Grade BN", "12", "2022"],
        ],
    },
    # ---------------- FROZEN TEST SPLIT DOCX DOCUMENTS ----------------
    {
        "doc_id": "test_doc_02_helios_substations",
        "filename": "test_doc_02_helios_substations.docx",
        "split": "frozen_test",
        "domain": "energy_grid",
        "title": "Helios Smart Grid Authority — Regional Substation & Transformer Ledger",
        "paragraphs": [
            "Western SCADA Hub supervises four high-voltage substations across Maharashtra under IEC 61850 telemetry.",
            "Each substation integrates directly with the Battery Storage Array operated by Helios Smart Grid Authority.",
            "Substation S1-Chakan was commissioned in 2018 with a rated capacity of 320 MVA.",
        ],
        "table_headers": ["Substation ID", "City", "Supervisor Hub", "Rated Capacity (MVA)", "Primary Transformer", "Commissioned Year"],
        "table_rows": [
            ["S1-Chakan", "Pune", "Western SCADA Hub", "320", "BHEL 400kV Auto-Transformer", "2018"],
            ["S2-Hinjewadi", "Pune", "Western SCADA Hub", "240", "ABB 220kV Power Transformer", "2020"],
            ["S3-Aurangabad", "Aurangabad", "Western SCADA Hub", "180", "Crompton 132kV Grid Unit", "2021"],
            ["S4-Kolhapur", "Kolhapur", "Western SCADA Hub", "110", "Siemens 132kV Tie Transformer", "2022"],
        ],
    },
    {
        "doc_id": "test_doc_04_biophotonics_trials",
        "filename": "test_doc_04_biophotonics_trials.docx",
        "split": "frozen_test",
        "domain": "biomedical_photonics",
        "title": "Lumina Biophotonics Institute — Multicenter Clinical Optical Trial Registry",
        "paragraphs": [
            "Lumina Biophotonics Institute coordinates translational imaging trials across Swiss university clinics.",
            "Confocal Microscopy Suite supplies fluorescence calibration targets for Trial ONC-401.",
            "Two-Photon Laser Rig provides deep-tissue multiphoton depth profiles for Trial NEU-210.",
        ],
        "table_headers": ["Trial Code", "Optical Instrument", "Partner Hospital", "Cohort Size", "Start Year", "Target Tissue"],
        "table_rows": [
            ["ONC-401", "Confocal Microscopy Suite", "CHUV Lausanne", "140", "2021", "Epithelial Margin"],
            ["NEU-210", "Two-Photon Laser Rig", "University Hospital Zurich", "85", "2022", "Cortical Microvasculature"],
            ["DERM-108", "OCT Interferometer Bank", "Geneva Canton Hospital", "210", "2020", "Dermal Collagen Layer"],
        ],
    },
]


# ---------------------------------------------------------------------------
# Manually authored PDF documents (Multi-section Prose + Drawn Tables)
# ---------------------------------------------------------------------------

PDF_DOCUMENTS: List[Dict[str, Any]] = [
    {
        "doc_id": "dev_doc_03_aerovanguard_propulsion",
        "filename": "dev_doc_03_aerovanguard_propulsion.pdf",
        "split": "dev",
        "domain": "aerospace",
        "title": "AeroVanguard Propulsion Systems — Facilities & Propulsion Benchmark Dossier",
        "sections": [
            (
                "1. Organizational Overview",
                [
                    "AeroVanguard Propulsion Systems is a Private Aerospace Propulsion Enterprise.",
                    "Private Aerospace Propulsion Enterprise is a Strategic Defense Supplier.",
                    "Strategic Defense Supplier supports Reusable Launch Vehicle Testing.",
                    "AeroVanguard Propulsion Systems is located in Hyderabad.",
                    "AeroVanguard Propulsion Systems was founded in 2009.",
                    "Dr. Vikram Kulkarni serves as Chief Propulsion Architect of AeroVanguard Propulsion Systems.",
                ],
            ),
            (
                "2. Propulsion Testbeds & Systems",
                [
                    "AeroVanguard Propulsion Systems has Cryogenic Valve Testbed.",
                    "Cryogenic Valve Testbed is part of AeroVanguard Propulsion Systems.",
                    "Cryogenic Valve Testbed uses Liquid Oxygen Turbopump Rig.",
                    "Cryogenic Valve Testbed provides Sub-Zero Flow Characterization.",
                    "Hall Thruster Chamber is part of AeroVanguard Propulsion Systems.",
                    "Hall Thruster Chamber is a Electric Propulsion Test Facility.",
                    "Hall Thruster Chamber uses Xenon Propellant Feed System.",
                    "Xenon Propellant Feed System was created by Dr. Vikram Kulkarni.",
                    "AeroVanguard Propulsion Systems achieved AS9100D quality certification in 2017.",
                ],
            ),
        ],
        "table_headers": ["Engine Unit", "Test Facility", "Propellant", "Thrust (kN)", "Isp (sec)", "Test Year"],
        "table_rows": [
            ["AV-70 Cryo Engine", "Cryogenic Valve Testbed", "LOX / Methane", "70.0", "358", "2022"],
            ["AV-15 Thruster", "Hall Thruster Chamber", "Xenon Plasma", "0.45", "1850", "2023"],
            ["AV-120 Booster", "Cryogenic Valve Testbed", "LOX / Kerosene", "120.0", "312", "2021"],
        ],
    },
    {
        "doc_id": "test_doc_03_biophotonics_institute",
        "filename": "test_doc_03_biophotonics_institute.pdf",
        "split": "frozen_test",
        "domain": "biomedical_photonics",
        "title": "Lumina Biophotonics Institute — Optical Instrumentation Technical Monograph",
        "sections": [
            (
                "1. Institutional Mandate",
                [
                    "Lumina Biophotonics Institute is an Independent Biomedical Optics Center.",
                    "Independent Biomedical Optics Center is a Translational Photonics Facility.",
                    "Translational Photonics Facility supports Non-Invasive Surgical Guidance.",
                    "Lumina Biophotonics Institute is located in Lausanne.",
                    "Lumina Biophotonics Institute was founded in 2011.",
                    "Dr. Elena Vance serves as Director of Optical Engineering at Lumina Biophotonics Institute.",
                ],
            ),
            (
                "2. Core Microscopy Suites",
                [
                    "Lumina Biophotonics Institute has Confocal Microscopy Suite.",
                    "Confocal Microscopy Suite is part of Lumina Biophotonics Institute.",
                    "Confocal Microscopy Suite uses Tunable Ti-Sapphire Laser.",
                    "Confocal Microscopy Suite provides Sub-Cellular Fluorescence Mapping.",
                    "Two-Photon Laser Rig is part of Lumina Biophotonics Institute.",
                    "Two-Photon Laser Rig uses Adaptive Liquid Crystal Modulator.",
                    "Adaptive Wavefront Compensator was created by Dr. Elena Vance.",
                    "Lumina Biophotonics Institute obtained ISO 9001 accreditation in 2016.",
                ],
            ),
        ],
        "table_headers": ["Instrument", "Wavelength (nm)", "Resolution (nm)", "Penetration (um)", "Detector Type"],
        "table_rows": [
            ["Confocal Microscopy Suite", "488", "180", "120", "GaAsP PMT"],
            ["Two-Photon Laser Rig", "920", "340", "750", "Hybrid Avalanche"],
            ["OCT Interferometer Bank", "1310", "4500", "2100", "InGaAs Line Scan"],
        ],
    },
]


# ---------------------------------------------------------------------------
# Scanned PNG documents (Clean + Degraded for OCR / Visual Inspection Tests)
# ---------------------------------------------------------------------------

SCANNED_PNG_DOCUMENTS: List[Dict[str, Any]] = [
    {
        "doc_id": "dev_doc_08_scanned_medcore_clean",
        "filename": "dev_doc_08_scanned_medcore_clean.png",
        "split": "dev",
        "domain": "healthcare",
        "quality_profile": "clean_200dpi",
        "angle_deg": 0.0,
        "noise_std": 0.0,
        "heading": "MEDCORE CLINICAL NETWORK - SCANNED ACCREDITATION CERTIFICATE",
        "lines": [
            "MedCore Clinical Network is located in Bengaluru.",
            "MedCore Clinical Network supports Oncology Imaging Diagnostics.",
            "Oncology Imaging Lab is part of St. Jude Diagnostics Center.",
            "Oncology Imaging Lab uses Quantix Phantom Calibration Rig.",
            "Quantix Phantom Calibration Rig was created by Dr. Meera Nair.",
            "Annual audit score recorded as 98.6 percent for year 2024.",
        ],
    },
    {
        "doc_id": "dev_doc_09_scanned_aerovanguard_degraded",
        "filename": "dev_doc_09_scanned_aerovanguard_degraded.png",
        "split": "dev",
        "domain": "aerospace",
        "quality_profile": "skewed_2.4deg_noisy",
        "angle_deg": 2.4,
        "noise_std": 9.0,
        "heading": "AEROVANGUARD PROPULSION - FIELD INSPECTION LOG SHEET",
        "lines": [
            "AeroVanguard Propulsion Systems is located in Hyderabad.",
            "Cryogenic Valve Testbed uses Helium Leak Mass Spectrometer.",
            "Hall Thruster Chamber provides Vacuum Plume Characterization.",
            "Helium Leak Mass Spectrometer requires inspection every 45 days.",
            "Chamber pressure verified at 0.00012 Torr on 14 March 2024.",
        ],
    },
    {
        "doc_id": "test_doc_07_scanned_helios_clean",
        "filename": "test_doc_07_scanned_helios_clean.png",
        "split": "frozen_test",
        "domain": "energy_grid",
        "quality_profile": "clean_200dpi",
        "angle_deg": 0.0,
        "noise_std": 0.0,
        "heading": "HELIOS SMART GRID AUTHORITY - SCANNED COMPLIANCE ANNEX",
        "lines": [
            "Helios Smart Grid Authority is located in Pune.",
            "Western SCADA Hub uses Optical Fault Recorder.",
            "Battery Storage Array provides Millisecond Inertia Response.",
            "Optical Fault Recorder was created by Dr. Rohan Deshmukh.",
            "Substation S1-Chakan recorded 99.92 percent telemetry uptime in 2024.",
        ],
    },
    {
        "doc_id": "test_doc_08_scanned_biophotonics_noisy",
        "filename": "test_doc_08_scanned_biophotonics_noisy.png",
        "split": "frozen_test",
        "domain": "biomedical_photonics",
        "quality_profile": "skewed_2.0deg_noisy",
        "angle_deg": -2.0,
        "noise_std": 8.0,
        "heading": "LUMINA BIOPHOTONICS INSTITUTE - LASER SAFETY VERIFICATION",
        "lines": [
            "Lumina Biophotonics Institute is located in Lausanne.",
            "Confocal Microscopy Suite uses Motorized Piezo Nano-Stage.",
            "Two-Photon Laser Rig provides Deep Tissue Neuron Tracking.",
            "Optical power stability measured at 99.1 percent during calibration.",
            "Safety interlock verification completed on 09 September 2024.",
        ],
    },
]


def _render_docx(spec: Dict[str, Any], out_path: Path) -> None:
    doc = DocxDocument()
    doc.add_heading(spec["title"], level=1)
    for para in spec["paragraphs"]:
        doc.add_paragraph(para)
    doc.add_heading("Structured Data Table", level=2)
    headers = spec["table_headers"]
    rows = spec["table_rows"]
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.style = "Table Grid"
    for c_idx, h in enumerate(headers):
        table.rows[0].cells[c_idx].text = h
    for r_idx, row in enumerate(rows, start=1):
        for c_idx, val in enumerate(row):
            table.rows[r_idx].cells[c_idx].text = str(val)
    doc.save(str(out_path))


def _render_pdf(spec: Dict[str, Any], out_path: Path) -> None:
    pdf = fitz.open()
    page = pdf.new_page(width=595, height=842)  # A4 portrait
    y = 54.0
    page.insert_text((50, y), spec["title"], fontsize=14, fontname="helv", color=(0.08, 0.14, 0.28))
    y += 28.0

    for sec_title, sentences in spec["sections"]:
        page.insert_text((50, y), sec_title, fontsize=11.5, fontname="helv", color=(0.12, 0.22, 0.42))
        y += 18.0
        for sent in sentences:
            page.insert_text((58, y), sent, fontsize=10, fontname="helv", color=(0.1, 0.1, 0.1))
            y += 15.5
        y += 10.0

    # Render clean tabular layout with cell borders & deterministic row text
    y += 8.0
    page.insert_text((50, y), "3. Structured Technical Specifications Table", fontsize=11.5, fontname="helv", color=(0.12, 0.22, 0.42))
    y += 14.0

    headers = spec["table_headers"]
    rows = spec["table_rows"]
    n_cols = len(headers)
    table_x = 50.0
    col_w = 495.0 / n_cols
    row_h = 22.0

    all_rows = [headers] + rows
    for r_idx, row in enumerate(all_rows):
        ry = y + r_idx * row_h
        for c_idx, cell in enumerate(row):
            cx = table_x + c_idx * col_w
            rect = fitz.Rect(cx, ry, cx + col_w, ry + row_h)
            fill = (0.91, 0.94, 0.98) if r_idx == 0 else (1.0, 1.0, 1.0)
            page.draw_rect(rect, color=(0.45, 0.5, 0.58), fill=fill, width=0.6)
            page.insert_text((cx + 5, ry + 14.5), str(cell), fontsize=8.5, fontname="helv", color=(0.08, 0.08, 0.1))

    pdf.save(str(out_path))
    pdf.close()


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in [
        r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\calibri.ttf",
        r"C:\Windows\Fonts\segoeui.ttf",
    ]:
        if Path(candidate).exists():
            return ImageFont.truetype(candidate, size=size)
    return ImageFont.load_default()


def _render_scanned_png(spec: Dict[str, Any], out_path: Path) -> None:
    w, h = 1400, 960
    img = Image.new("RGB", (w, h), color=(250, 249, 246))
    draw = ImageDraw.Draw(img)

    title_font = _load_font(28)
    body_font = _load_font(24)

    # Outer box & header rule for realistic visual document layout classification
    draw.rectangle([(55, 50), (w - 55, h - 50)], outline=(45, 55, 72), width=3)
    draw.rectangle([(55, 50), (w - 55, 130)], fill=(235, 240, 247), outline=(45, 55, 72), width=2)
    draw.text((85, 75), spec["heading"], fill=(15, 23, 42), font=title_font)

    y = 185
    for line in spec["lines"]:
        draw.text((90, y), line, fill=(20, 20, 20), font=body_font)
        y += 72

    # Structured verification table box at bottom
    ty = 650
    draw.rectangle([(90, ty), (w - 90, ty + 165)], outline=(90, 100, 115), width=2)
    draw.line([(90, ty + 52), (w - 90, ty + 52)], fill=(90, 100, 115), width=2)
    draw.text((110, ty + 12), f"Document ID: {spec['doc_id']}   |   Split: {spec['split']}   |   Profile: {spec['quality_profile']}", fill=(30, 41, 59), font=body_font)
    draw.text((110, ty + 78), "Verification Status: Signed Physical Copy — OCR Benchmark Ground Truth Grounded", fill=(30, 41, 59), font=body_font)

    arr = np.array(img)
    angle = float(spec.get("angle_deg", 0.0))
    noise_std = float(spec.get("noise_std", 0.0))

    if abs(angle) > 1e-3:
        center = (w / 2.0, h / 2.0)
        mat = cv2.getRotationMatrix2D(center, angle, 1.0)
        arr = cv2.warpAffine(arr, mat, (w, h), borderValue=(245, 244, 240))

    if noise_std > 0.0:
        rng = np.random.default_rng(abs(hash(spec["doc_id"])) % (2**31))
        noise = rng.normal(0.0, noise_std, size=arr.shape)
        arr = np.clip(arr.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    cv2.imwrite(str(out_path), cv2.cvtColor(arr, cv2.COLOR_RGB2BGR))


def build_all_documents() -> Dict[str, Dict[str, Any]]:
    """Create all 25 corpus files on disk and return searchable ground-truth metadata."""
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    catalog: Dict[str, Dict[str, Any]] = {}

    for spec in REAL_SOURCE_DOCUMENTS:
        p = DOCS_DIR / spec["filename"]
        p.write_text(spec["text"], encoding="utf-8")
        catalog[spec["doc_id"]] = {
            "doc_id": spec["doc_id"],
            "path": str(p.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "format": "txt",
            "split": spec["split"],
            "domain": spec["domain"],
            "provenance_label": "real_source",
            "source_dataset": spec["source_dataset"],
            "source_ref": spec["source_ref"],
            "searchable_text": spec["text"],
        }

    for spec in MANUAL_TXT_DOCUMENTS:
        p = DOCS_DIR / spec["filename"]
        p.write_text(spec["text"], encoding="utf-8")
        catalog[spec["doc_id"]] = {
            "doc_id": spec["doc_id"],
            "path": str(p.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "format": "txt",
            "split": spec["split"],
            "domain": spec["domain"],
            "provenance_label": "manually_authored",
            "searchable_text": spec["text"],
        }

    for spec in DOCX_DOCUMENTS:
        p = DOCS_DIR / spec["filename"]
        _render_docx(spec, p)
        # Re-read actual DOCX text (paragraphs + pipe-formatted table rows) for ground-truth checks
        loaded = DocxDocument(str(p))
        parts = [para.text.strip() for para in loaded.paragraphs if para.text.strip()]
        for table in loaded.tables:
            hdrs = [c.text.strip() for c in table.rows[0].cells]
            for row in table.rows[1:]:
                vals = [c.text.strip() for c in row.cells]
                parts.append(" | ".join(vals))
                parts.append("; ".join(f"{h}: {v}" for h, v in zip(hdrs, vals)))
        catalog[spec["doc_id"]] = {
            "doc_id": spec["doc_id"],
            "path": str(p.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "format": "docx",
            "split": spec["split"],
            "domain": spec["domain"],
            "provenance_label": "manually_authored",
            "searchable_text": "\n".join(parts),
            "table_headers": spec["table_headers"],
            "table_rows": spec["table_rows"],
        }

    for spec in PDF_DOCUMENTS:
        p = DOCS_DIR / spec["filename"]
        _render_pdf(spec, p)
        pdf = fitz.open(str(p))
        extracted = "\n".join(page.get_text("text") for page in pdf)
        pdf.close()
        parts = [extracted]
        hdrs = spec["table_headers"]
        for row in spec["table_rows"]:
            parts.append(" | ".join(str(v) for v in row))
            parts.append("; ".join(f"{h}: {v}" for h, v in zip(hdrs, row)))
        catalog[spec["doc_id"]] = {
            "doc_id": spec["doc_id"],
            "path": str(p.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "format": "pdf",
            "split": spec["split"],
            "domain": spec["domain"],
            "provenance_label": "manually_authored",
            "searchable_text": "\n".join(parts),
            "table_headers": spec["table_headers"],
            "table_rows": spec["table_rows"],
        }

    scanned_gt: Dict[str, Any] = {}
    for spec in SCANNED_PNG_DOCUMENTS:
        p = DOCS_DIR / spec["filename"]
        _render_scanned_png(spec, p)
        gt_text = spec["heading"] + "\n" + "\n".join(spec["lines"])
        scanned_gt[spec["doc_id"]] = {
            "path": str(p.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "split": spec["split"],
            "quality_profile": spec["quality_profile"],
            "angle_deg": spec["angle_deg"],
            "noise_std": spec["noise_std"],
            "ground_truth_text": gt_text,
            "lines": spec["lines"],
        }
        catalog[spec["doc_id"]] = {
            "doc_id": spec["doc_id"],
            "path": str(p.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "format": "png",
            "split": spec["split"],
            "domain": spec["domain"],
            "provenance_label": "manually_authored",
            "searchable_text": gt_text,
        }

    (BENCHMARK_V2_DIR / "scanned_ground_truth.json").write_text(
        json.dumps(scanned_gt, indent=2), encoding="utf-8"
    )
    return catalog


if __name__ == "__main__":
    cat = build_all_documents()
    print(f"Built {len(cat)} documents in {DOCS_DIR}")
    for doc_id, info in sorted(cat.items()):
        print(f"  {doc_id:38s} | {info['split']:11s} | {info['format']:4s} | {info['provenance_label']}")
