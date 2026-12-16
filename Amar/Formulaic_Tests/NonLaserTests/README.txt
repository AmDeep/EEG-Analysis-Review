NON-LASER PAIN / EEG FORMULA ANALYSIS PACKAGE
Analysis cut-off: 16 December 2026

PACKAGE CONTENTS
- reports/: detailed statistical analysis report (DOCX)
- workbooks/: companion analysis workbook
- figures/: figures embedded in the report
- reproducibility/: report-generation Python script
- source_materials/: project formula implementation/catalogue, earlier analysis report,
  dataset inventory files, expanded-analysis script and supporting source files

KEY EVIDENCE BOUNDARY
1. Gozzi non-laser EEG summary-feature analysis: held-out participant results carried forward
   from the documented analysis run. It used 11,121 pain-event observations from 116
   retained participants, with 2,220 held-out observations from 24 people.
2. The earlier 342-formula run is a separate analysis with different row aggregation/split;
   it is not pooled with the newer Gozzi results.
3. NEMAR nm001197: participant-level HFS and pinprick NRS data are analysed for 16 people.
   The EEG recordings are available in the public dataset, but this package does not contain
   extracted EEG feature rows aligned to these condition-level pain ratings.
4. NEMAR on008349 and other sources are retained in the dataset register. Metadata/events
   have been inspected in selected cases, but the raw EEG was not processed here.
5. No missing EEG features, predictions, coefficients or pain ratings were fabricated.
   The formula catalogue records all 40 registry IDs; the 342-formula search is separate.

The XLSX includes model benchmark metrics, calibration trends, residual variance tests,
the 342-formula summary and transformation families, participant-level nm001197 ratings,
the F00-F39 catalogue, dataset coverage, execution status and source links.

This is an exploratory research package, not a clinically validated pain instrument.
