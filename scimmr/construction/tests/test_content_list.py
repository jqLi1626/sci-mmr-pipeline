from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from scimmr.construction.shared.content_list import build_context_bundle
from scimmr.construction.shared.manual_reference_candidates import (
    extract_citation_hint,
    find_origin_pdf,
    infer_ref_type_from_citation_hint,
    infer_source_block_index,
    manual_reference_json_path,
    normalize_manual_reference_candidates,
    serialize_manual_reference_media_path,
)
from PIL import Image

from scimmr.construction.shared.reference_candidates import extract_reference_candidates, prepare_reference_candidate_previews
from scimmr.construction.shared.reference_context import (
    assign_reference_ids,
    build_reference_context_cards,
    hydrate_reference_context_on_nodes,
    sanitize_reference_introduction,
)
from scimmr.construction.manual_ref_review import _paper_ids_for_shard, _persist_candidates, ReviewPaper

class ReferenceCandidateExtractionTests(unittest.TestCase):
    def test_paper_ids_for_shard_splits_sorted_ids_evenly(self) -> None:
        paper_ids = [f"paper_{index}" for index in range(10, 0, -1)]

        shards = [
            _paper_ids_for_shard(paper_ids, shard_index=index, shard_count=5)
            for index in range(1, 6)
        ]

        self.assertEqual([len(shard) for shard in shards], [2, 2, 2, 2, 2])
        self.assertEqual([paper_id for shard in shards for paper_id in shard], sorted(paper_ids))

    def test_extract_citation_hint_supports_figure_and_table(self) -> None:
        self.assertEqual(
            extract_citation_hint("Figure 8. Grouped caption.", ref_type="figure_ref"),
            "Figure 8",
        )
        self.assertEqual(
            extract_citation_hint("Extended Data Fig. 3 | Example.", ref_type="figure_ref"),
            "Extended Data Figure 3",
        )
        self.assertEqual(
            extract_citation_hint("Table 5. Example.", ref_type="table_ref"),
            "Table 5",
        )
        self.assertEqual(
            extract_citation_hint("Extended Data Table 2 | Background components.", ref_type="table_ref"),
            "Extended Data Table 2",
        )
        self.assertEqual(
            extract_citation_hint("Supplementary Fig. 7 | Example.", ref_type="figure_ref"),
            "Supplementary Figure S7",
        )
        self.assertEqual(
            extract_citation_hint("Figure S3. Example.", ref_type="figure_ref"),
            "Supplementary Figure S3",
        )
        self.assertEqual(
            extract_citation_hint("Table 2. Contrast with Figure 1."),
            "Table 2",
        )
        self.assertEqual(infer_ref_type_from_citation_hint("Table 2"), "table_ref")
        self.assertEqual(infer_ref_type_from_citation_hint("Extended Data Table 2"), "table_ref")
        self.assertEqual(infer_ref_type_from_citation_hint("Extended Data Figure 3"), "figure_ref")
        self.assertEqual(infer_ref_type_from_citation_hint("Supplementary Figure S3"), "figure_ref")
        self.assertIsNone(extract_citation_hint("No label here.", ref_type="figure_ref"))

    def test_find_origin_pdf_falls_back_to_plain_origin_pdf(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            paper_dir = Path(tmpdir)
            origin_pdf = paper_dir / "origin.pdf"
            origin_pdf.write_bytes(b"%PDF-1.4\n")

            self.assertEqual(find_origin_pdf(paper_dir), origin_pdf.resolve())

    def test_find_origin_pdf_prefers_named_origin_pdf(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            paper_dir = Path(tmpdir)
            origin_pdf = paper_dir / "origin.pdf"
            named_origin_pdf = paper_dir / "paper_origin.pdf"
            origin_pdf.write_bytes(b"%PDF-1.4\n")
            named_origin_pdf.write_bytes(b"%PDF-1.4\n")

            self.assertEqual(find_origin_pdf(paper_dir), named_origin_pdf.resolve())

    def test_infer_source_block_index_anchors_to_next_block_after_bbox(self) -> None:
        pages = [[
            {"type": "paragraph", "bbox": [0, 0, 100, 20], "content": {"paragraph_content": []}},
            {"type": "paragraph", "bbox": [0, 50, 100, 70], "content": {"paragraph_content": []}},
            {"type": "paragraph", "bbox": [0, 90, 100, 110], "content": {"paragraph_content": []}},
        ]]
        selected_bbox = [0, 40, 100, 48]
        self.assertEqual(
            infer_source_block_index(pages, page_index=1, selected_bbox=selected_bbox),
            1,
        )

    def test_infer_source_block_index_falls_back_to_last_block(self) -> None:
        pages = [[
            {"type": "paragraph", "bbox": [0, 0, 100, 20], "content": {"paragraph_content": []}},
            {"type": "paragraph", "bbox": [0, 50, 100, 70], "content": {"paragraph_content": []}},
        ]]
        selected_bbox = [0, 80, 100, 95]
        self.assertEqual(
            infer_source_block_index(pages, page_index=1, selected_bbox=selected_bbox),
            1,
        )

    def test_extract_reference_candidates_groups_multiple_crops_under_one_figure(self) -> None:
        pages = [
            [
                {
                    "type": "image",
                    "bbox": [0, 0, 100, 80],
                    "content": {
                        "image_source": {"path": "images/a.jpg"},
                        "image_caption": [],
                        "image_footnote": [],
                    },
                },
                {
                    "type": "image",
                    "bbox": [100, 0, 200, 80],
                    "content": {
                        "image_source": {"path": "images/b.jpg"},
                        "image_caption": [],
                        "image_footnote": [],
                    },
                },
                {
                    "type": "image",
                    "bbox": [0, 80, 200, 120],
                    "content": {
                        "image_source": {"path": "images/c.jpg"},
                        "image_caption": [{"type": "text", "content": "Figure 8. Grouped caption."}],
                        "image_footnote": [],
                    },
                },
            ]
        ]

        rows, warnings = extract_reference_candidates(pages, source_root=Path("/tmp/paper"))

        self.assertEqual(warnings, [])
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["candidate_id"], "cand_001")
        self.assertEqual(rows[0]["ref_type"], "figure_ref")
        self.assertEqual(rows[0]["citation_hint"], "Figure 8")
        self.assertEqual(rows[0]["doc_order"], 1)
        self.assertEqual(len(rows[0]["source_media_paths"]), 3)
        self.assertTrue(rows[0]["source_media_paths"][0].endswith("/images/a.jpg"))

    def test_extract_reference_candidates_splits_multi_label_caption(self) -> None:
        pages = [
            [
                {
                    "type": "image",
                    "bbox": [0, 0, 100, 80],
                    "content": {
                        "image_source": {"path": "images/a.jpg"},
                        "image_caption": [],
                        "image_footnote": [],
                    },
                },
                {
                    "type": "image",
                    "bbox": [100, 0, 200, 80],
                    "content": {
                        "image_source": {"path": "images/b.jpg"},
                        "image_caption": [{"type": "text", "content": "Figure 2. First figure. Figure 3. Second figure."}],
                        "image_footnote": [],
                    },
                },
            ]
        ]

        rows, warnings = extract_reference_candidates(pages, source_root=Path("/tmp/paper"))

        self.assertEqual(warnings, [])
        self.assertEqual([row["citation_hint"] for row in rows], ["Figure 2", "Figure 3"])
        self.assertEqual(rows[0]["note"], "split_from_multi_label_caption")
        self.assertEqual(rows[1]["note"], "split_from_multi_label_caption")
        self.assertEqual(len(rows[0]["source_media_paths"]), 1)
        self.assertEqual(len(rows[1]["source_media_paths"]), 1)

    def test_extract_reference_candidates_preserves_extended_data_figure_labels(self) -> None:
        pages = [
            [
                {
                    "type": "image",
                    "bbox": [0, 0, 100, 80],
                    "content": {
                        "image_source": {"path": "images/a.jpg"},
                        "image_caption": [
                            {"type": "text", "content": "Extended Data Fig. 3 | Metabolomic evaluations show distinct recovery dynamics."}
                        ],
                        "image_footnote": [],
                    },
                }
            ]
        ]

        rows, warnings = extract_reference_candidates(pages, source_root=Path("/tmp/paper"))

        self.assertEqual(warnings, [])
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["citation_hint"], "Extended Data Figure 3")

    def test_extract_reference_candidates_preserves_extended_data_table_labels(self) -> None:
        pages = [
            [
                {
                    "type": "table",
                    "bbox": [0, 0, 100, 80],
                    "content": {
                        "table_caption": [
                            {"type": "text", "content": "Extended Data Table 2 | Background components."}
                        ],
                    },
                }
            ]
        ]

        rows, warnings = extract_reference_candidates(pages, source_root=Path("/tmp/paper"))

        self.assertEqual(warnings, [])
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["ref_type"], "table_ref")
        self.assertEqual(rows[0]["citation_hint"], "Extended Data Table 2")

    def test_extract_reference_candidates_preserves_supplementary_figure_labels(self) -> None:
        pages = [
            [
                {
                    "type": "image",
                    "bbox": [0, 0, 100, 80],
                    "content": {
                        "image_source": {"path": "images/a.jpg"},
                        "image_caption": [
                            {"type": "text", "content": "Supplementary Figure 6 | Additional assay results."}
                        ],
                        "image_footnote": [],
                    },
                }
            ]
        ]

        rows, warnings = extract_reference_candidates(pages, source_root=Path("/tmp/paper"))

        self.assertEqual(warnings, [])
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["citation_hint"], "Supplementary Figure S6")

    def test_extract_reference_candidates_warns_on_missing_total_caption(self) -> None:
        pages = [
            [
                {
                    "type": "image",
                    "bbox": [0, 0, 100, 80],
                    "content": {
                        "image_source": {"path": "images/a.jpg"},
                        "image_caption": [],
                        "image_footnote": [],
                    },
                }
            ]
        ]

        rows, warnings = extract_reference_candidates(pages, source_root=Path("/tmp/paper"))

        self.assertEqual(rows, [])
        self.assertEqual(len(warnings), 1)
        self.assertEqual(warnings[0]["reason"], "missing_total_figure_caption")

    def test_extract_reference_candidates_binds_cross_page_same_figure_caption(self) -> None:
        pages = [
            [
                {
                    "type": "image",
                    "bbox": [0, 0, 100, 80],
                    "content": {
                        "image_source": {"path": "images/a.jpg"},
                        "image_caption": [{"type": "text", "content": "a"}],
                        "image_footnote": [{"type": "text", "content": "Extended Data Fig. 1 | See next page for caption."}],
                    },
                },
                {
                    "type": "image",
                    "bbox": [100, 0, 200, 80],
                    "content": {
                        "image_source": {"path": "images/b.jpg"},
                        "image_caption": [{"type": "text", "content": "b"}],
                        "image_footnote": [],
                    },
                },
            ],
            [
                {
                    "type": "paragraph",
                    "content": {
                        "paragraph_content": [
                            {
                                "type": "text",
                                "content": "Extended Data Fig. 1 | Western diet impairs microbiome taxonomic and biomass recovery from antibiotics.",
                            }
                        ]
                    },
                }
            ],
        ]

        rows, warnings = extract_reference_candidates(pages, source_root=Path("/tmp/paper"))

        self.assertEqual(warnings, [])
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["citation_hint"], "Extended Data Figure 1")
        self.assertEqual(rows[0]["source_pages"], [1])
        self.assertEqual(len(rows[0]["source_media_paths"]), 2)

    def test_build_context_bundle_prefers_manual_reference_candidates(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            paper_dir = Path(tmpdir) / "computer" / "paper_001"
            paper_dir.mkdir(parents=True)
            content_list_path = paper_dir / "content_list_v2.json"
            content_list_path.write_text(
                json_text([
                    [
                        {
                            "type": "title",
                            "bbox": [0, 0, 100, 20],
                            "content": {"title_content": [{"type": "text", "content": "Demo"}], "level": 1},
                        },
                        {
                            "type": "paragraph",
                            "bbox": [0, 30, 100, 50],
                            "content": {"paragraph_content": [{"type": "text", "content": "Body text."}]},
                        },
                    ]
                ]),
                encoding="utf-8",
            )
            media_path = paper_dir / "manual_reference_candidates" / "media" / "manual_cand_001.png"
            media_path.parent.mkdir(parents=True)
            Image.new("RGB", (20, 20), "white").save(media_path)
            manual_reference_json_path(content_list_path).write_text(
                json_text(
                    [
                        {
                            "candidate_id": "manual_cand_001",
                            "ref_type": "figure_ref",
                            "caption_text": "Figure 9. Manual candidate.",
                            "page_index": 1,
                            "source_bboxes": [[0, 21, 100, 28]],
                            "source_media_paths": [str(media_path)],
                        }
                    ]
                ),
                encoding="utf-8",
            )

            bundle = build_context_bundle(content_list_path)

        self.assertEqual(bundle["reference_candidates"][0]["candidate_id"], "manual_cand_001")
        self.assertEqual(bundle["reference_candidates"][0]["citation_hint"], "Figure 9")
        self.assertIn("[REFERENCE_CANDIDATE manual_cand_001 | figure_ref | Figure 9]", bundle["body_text"])

    def test_serialize_manual_reference_media_path_prefers_relative_path_inside_paper_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            paper_dir = Path(tmpdir) / "chemistry" / "paper_001"
            media_path = paper_dir / "manual_reference_candidates" / "media" / "manual_cand_001.png"
            media_path.parent.mkdir(parents=True)
            media_path.write_bytes(b"png")

            rel = serialize_manual_reference_media_path(paper_dir, media_path)

        self.assertEqual(rel, "manual_reference_candidates/media/manual_cand_001.png")

    def test_normalize_manual_reference_candidates_resolves_relative_media_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            paper_dir = Path(tmpdir) / "physics" / "paper_001"
            paper_dir.mkdir(parents=True)
            media_path = paper_dir / "manual_reference_candidates" / "media" / "manual_cand_001.png"
            media_path.parent.mkdir(parents=True)
            media_path.write_bytes(b"png")

            rows, warnings = normalize_manual_reference_candidates(
                [
                    {
                        "candidate_id": "manual_cand_001",
                        "ref_type": "figure_ref",
                        "caption_text": "Figure 1. Demo.",
                        "page_index": 1,
                        "source_bboxes": [[0, 0, 10, 10]],
                        "source_media_paths": ["manual_reference_candidates/media/manual_cand_001.png"],
                    }
                ],
                pages=[[{"type": "paragraph", "bbox": [0, 20, 100, 40], "content": {"paragraph_content": []}}]],
                paper_dir=paper_dir,
            )

        self.assertEqual(warnings, [])
        self.assertEqual(rows[0]["source_media_paths"], [str(media_path.resolve())])

    def test_normalize_manual_reference_candidates_rehomes_legacy_candidate_absolute_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            paper_dir = root / "chemistry" / "paper_001"
            paper_dir.mkdir(parents=True)
            media_path = paper_dir / "manual_reference_candidates" / "media" / "manual_cand_001.png"
            media_path.parent.mkdir(parents=True)
            media_path.write_bytes(b"png")
            legacy_path = (
                root
                / "chemistry_candidate"
                / "paper_001"
                / "manual_reference_candidates"
                / "media"
                / "manual_cand_001.png"
            )

            rows, warnings = normalize_manual_reference_candidates(
                [
                    {
                        "candidate_id": "manual_cand_001",
                        "ref_type": "figure_ref",
                        "caption_text": "Figure 1. Demo.",
                        "page_index": 1,
                        "source_bboxes": [[0, 0, 10, 10]],
                        "source_media_paths": [str(legacy_path)],
                    }
                ],
                pages=[[{"type": "paragraph", "bbox": [0, 20, 100, 40], "content": {"paragraph_content": []}}]],
                paper_dir=paper_dir,
            )

        self.assertEqual(warnings, [])
        self.assertEqual(rows[0]["source_media_paths"], [str(media_path.resolve())])

    def test_persist_candidates_writes_relative_media_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            paper_dir = Path(tmpdir) / "chemistry" / "paper_001"
            paper_dir.mkdir(parents=True)
            content_list_path = paper_dir / "content_list_v2.json"
            content_list_path.write_text("[]", encoding="utf-8")
            pdf_path = paper_dir / "origin.pdf"
            pdf_path.write_bytes(b"%PDF-1.4\n")
            media_path = paper_dir / "manual_reference_candidates" / "media" / "manual_cand_001.png"
            media_path.parent.mkdir(parents=True)
            media_path.write_bytes(b"png")
            paper = ReviewPaper(
                paper_id="chemistry/paper_001",
                paper_dir=paper_dir,
                content_list_path=content_list_path,
                pdf_path=pdf_path,
                title="Demo",
                page_count=1,
            )

            _persist_candidates(
                paper,
                [
                    {
                        "candidate_id": "manual_cand_001",
                        "ref_type": "figure_ref",
                        "caption_text": "Figure 1. Demo.",
                        "citation_hint": "Figure 1",
                        "page_index": 1,
                        "source_block_index": 0,
                        "source_pages": [1],
                        "source_media_paths": [str(media_path.resolve())],
                        "source_bboxes": [[0, 0, 10, 10]],
                        "doc_order": 1,
                        "note": None,
                    }
                ],
            )
            raw = manual_reference_json_path(content_list_path).read_text(encoding="utf-8")

        self.assertIn("manual_reference_candidates/media/manual_cand_001.png", raw)
        self.assertNotIn(str(media_path.resolve()), raw)

    def test_extract_reference_candidates_does_not_bind_cross_page_different_figure_caption(self) -> None:
        pages = [
            [
                {
                    "type": "image",
                    "bbox": [0, 0, 100, 80],
                    "content": {
                        "image_source": {"path": "images/a.jpg"},
                        "image_caption": [{"type": "text", "content": "a"}],
                        "image_footnote": [{"type": "text", "content": "Extended Data Fig. 1 | See next page for caption."}],
                    },
                }
            ],
            [
                {
                    "type": "paragraph",
                    "content": {
                        "paragraph_content": [
                            {
                                "type": "text",
                                "content": "Extended Data Fig. 2 | Other caption.",
                            }
                        ]
                    },
                }
            ],
        ]

        rows, warnings = extract_reference_candidates(pages, source_root=Path("/tmp/paper"))

        self.assertEqual(rows, [])
        self.assertEqual(len(warnings), 1)
        self.assertEqual(warnings[0]["reason"], "missing_total_figure_caption")

    def test_extract_reference_candidates_only_waits_one_page_for_cross_page_caption(self) -> None:
        pages = [
            [
                {
                    "type": "image",
                    "bbox": [0, 0, 100, 80],
                    "content": {
                        "image_source": {"path": "images/a.jpg"},
                        "image_caption": [{"type": "text", "content": "a"}],
                        "image_footnote": [{"type": "text", "content": "Extended Data Fig. 1 | See next page for caption."}],
                    },
                }
            ],
            [
                {
                    "type": "paragraph",
                    "content": {
                        "paragraph_content": [{"type": "text", "content": "Intervening text without caption."}]
                    },
                }
            ],
            [
                {
                    "type": "paragraph",
                    "content": {
                        "paragraph_content": [
                            {
                                "type": "text",
                                "content": "Extended Data Fig. 1 | Late caption that should not bind.",
                            }
                        ]
                    },
                }
            ],
        ]

        rows, warnings = extract_reference_candidates(pages, source_root=Path("/tmp/paper"))

        self.assertEqual(rows, [])
        self.assertEqual(len(warnings), 1)
        self.assertEqual(warnings[0]["reason"], "missing_total_figure_caption")


def json_text(value: object) -> str:
    import json

    return json.dumps(value, ensure_ascii=False, indent=2)

    def test_extract_reference_candidates_keeps_caption_group_rectangular(self) -> None:
        pages = [
            [
                {
                    "type": "image",
                    "bbox": [0, 0, 100, 80],
                    "content": {
                        "image_source": {"path": "images/a1.jpg"},
                        "image_caption": [],
                        "image_footnote": [],
                    },
                },
                {
                    "type": "image",
                    "bbox": [100, 0, 200, 80],
                    "content": {
                        "image_source": {"path": "images/a2.jpg"},
                        "image_caption": [],
                        "image_footnote": [],
                    },
                },
                {
                    "type": "image",
                    "bbox": [0, 80, 100, 160],
                    "content": {
                        "image_source": {"path": "images/a3.jpg"},
                        "image_caption": [],
                        "image_footnote": [],
                    },
                },
                {
                    "type": "image",
                    "bbox": [100, 80, 200, 160],
                    "content": {
                        "image_source": {"path": "images/a4.jpg"},
                        "image_caption": [],
                        "image_footnote": [{"type": "text", "content": "legend"}],
                    },
                },
                {
                    "type": "image",
                    "bbox": [0, 220, 100, 300],
                    "content": {
                        "image_source": {"path": "images/b1.jpg"},
                        "image_caption": [{"type": "text", "content": "Figure 5. Rectangular group caption."}],
                        "image_footnote": [],
                    },
                },
                {
                    "type": "image",
                    "bbox": [100, 220, 200, 300],
                    "content": {
                        "image_source": {"path": "images/b2.jpg"},
                        "image_caption": [{"type": "text", "content": "Figure 6. Next figure caption."}],
                        "image_footnote": [],
                    },
                },
            ]
        ]

        rows, warnings = extract_reference_candidates(pages, source_root=Path("/tmp/paper"))

        self.assertEqual(warnings, [])
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["citation_hint"], "Figure 5")
        self.assertEqual(len(rows[0]["source_media_paths"]), 4)
        self.assertTrue(all(not path.endswith("/images/b1.jpg") for path in rows[0]["source_media_paths"]))
        self.assertEqual(rows[1]["citation_hint"], "Figure 6")
        self.assertEqual(len(rows[1]["source_media_paths"]), 2)
        self.assertTrue(rows[1]["source_media_paths"][0].endswith("/images/b1.jpg"))
        self.assertTrue(rows[1]["source_media_paths"][1].endswith("/images/b2.jpg"))

    def test_build_context_bundle_exposes_reference_candidates(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            content_path = root / "demo_content_list_v2.json"
            content_path.write_text(
                """[
  [
    {
      "type": "paragraph",
      "content": {"paragraph_content": [{"type": "text", "content": "Body mention for Figure 1."}]}
    },
    {
      "type": "image",
      "bbox": [0, 0, 100, 80],
      "content": {
        "image_source": {"path": "images/a.jpg"},
        "image_caption": [{"type": "text", "content": "Figure 1. Example caption."}],
        "image_footnote": []
      }
    }
  ]
]""",
                encoding="utf-8",
            )

            bundle = build_context_bundle(content_path)

        self.assertEqual(len(bundle["reference_candidates"]), 1)
        self.assertEqual(bundle["reference_candidates"][0]["caption_text"], "Figure 1. Example caption.")
        self.assertIn("Body mention for Figure 1.", bundle["body_text"])
        self.assertIn("[REFERENCE_CANDIDATE cand_001 | figure_ref | Figure 1]", bundle["body_text"])
        self.assertNotIn("images/a.jpg", bundle["body_text"])

    def test_build_context_bundle_keeps_appendix_and_skips_reference_lists_without_truncating(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            content_path = root / "demo_content_list_v2.json"
            content_path.write_text(
                """[
  [
    {
      "type": "title",
      "content": {"title_content": [{"type": "text", "content": "Introduction"}], "level": 1}
    },
    {
      "type": "paragraph",
      "content": {"paragraph_content": [{"type": "text", "content": "Main body text."}]}
    },
    {
      "type": "list",
      "content": {
        "list_type": "text_list",
        "list_items": [{"item_type": "text", "item_content": [{"type": "text", "content": "Bullet finding."}]}]
      }
    },
    {
      "type": "equation_interline",
      "content": {"math_content": "x = y + z", "math_type": "latex", "image_source": {"path": "images/eq.jpg"}}
    }
  ],
  [
    {
      "type": "title",
      "content": {"title_content": [{"type": "text", "content": "Appendix"}], "level": 1}
    },
    {
      "type": "paragraph",
      "content": {"paragraph_content": [{"type": "text", "content": "Appendix detail."}]}
    },
    {
      "type": "title",
      "content": {"title_content": [{"type": "text", "content": "References"}], "level": 1}
    },
    {
      "type": "list",
      "content": {
        "list_type": "reference_list",
        "list_items": [{"item_type": "text", "item_content": [{"type": "text", "content": "Ref entry."}]}]
      }
    },
    {
      "type": "paragraph",
      "content": {"paragraph_content": [{"type": "text", "content": "Post-reference narrative still appears in JSON order."}]}
    }
  ]
]""",
                encoding="utf-8",
            )

            bundle = build_context_bundle(content_path)

        self.assertIn("# Introduction", bundle["body_text"])
        self.assertIn("Main body text.", bundle["body_text"])
        self.assertIn("Bullet finding.", bundle["body_text"])
        self.assertIn("[EQUATION] x = y + z", bundle["body_text"])
        self.assertIn("# Appendix", bundle["body_text"])
        self.assertIn("Appendix detail.", bundle["body_text"])
        self.assertIn("# References", bundle["body_text"])
        self.assertIn("Post-reference narrative still appears in JSON order.", bundle["body_text"])
        self.assertNotIn("Ref entry.", bundle["body_text"])
        self.assertEqual(
            set(bundle),
            {"body_text", "reference_candidates", "candidate_warnings", "truncated"},
        )

    def test_prepare_reference_candidate_previews_stitches_table_candidates(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            left = root / "left.jpg"
            right = root / "right.jpg"
            Image.new("RGB", (30, 20), "red").save(left)
            Image.new("RGB", (30, 20), "blue").save(right)

            prepared = prepare_reference_candidate_previews(
                [
                    {
                        "candidate_id": "cand_002",
                        "ref_type": "table_ref",
                        "source_media_paths": [str(left), str(right)],
                        "source_bboxes": [[0, 0, 30, 20], [30, 0, 60, 20]],
                    }
                ],
                output_dir=root / "candidate_previews",
            )

            preview_path = Path(str(prepared[0]["preview_media_path"]))
            self.assertTrue(preview_path.is_file())
            self.assertNotEqual(preview_path, left)
            self.assertEqual(preview_path.suffix, ".png")

    def test_prepare_reference_candidate_previews_copies_single_source_candidate_into_output_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            source = root / "figure.jpg"
            Image.new("RGB", (30, 20), "red").save(source)

            prepared = prepare_reference_candidate_previews(
                [
                    {
                        "candidate_id": "cand_001",
                        "ref_type": "figure_ref",
                        "source_media_paths": [str(source)],
                    }
                ],
                output_dir=root / "candidate_previews",
            )

            preview_path = Path(str(prepared[0]["preview_media_path"]))
            self.assertTrue(preview_path.is_file())
            self.assertNotEqual(preview_path, source.resolve())
            self.assertEqual(preview_path.parent, (root / "candidate_previews").resolve())
            self.assertEqual(preview_path.suffix, ".jpg")

    def test_prepare_reference_candidate_previews_drops_non_rectangular_trailing_crop(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            a = root / "a.jpg"
            b = root / "b.jpg"
            c = root / "c.jpg"
            d = root / "d.jpg"
            extra = root / "extra.jpg"
            Image.new("RGB", (30, 20), "red").save(a)
            Image.new("RGB", (30, 20), "blue").save(b)
            Image.new("RGB", (30, 20), "green").save(c)
            Image.new("RGB", (30, 20), "yellow").save(d)
            Image.new("RGB", (30, 20), "black").save(extra)

            prepared = prepare_reference_candidate_previews(
                [
                    {
                        "candidate_id": "cand_007",
                        "ref_type": "figure_ref",
                        "source_media_paths": [str(a), str(b), str(c), str(d), str(extra)],
                        "source_bboxes": [
                            [0, 0, 30, 20],
                            [30, 0, 60, 20],
                            [0, 20, 30, 40],
                            [30, 20, 60, 40],
                            [0, 80, 30, 100],
                        ],
                    }
                ],
                output_dir=root / "candidate_previews",
            )

            preview_path = Path(str(prepared[0]["preview_media_path"]))
            self.assertTrue(preview_path.is_file())
            self.assertEqual(preview_path.suffix, ".png")
            with Image.open(preview_path) as stitched:
                self.assertEqual(stitched.size, (60, 40))

    def test_prepare_reference_candidate_previews_preserves_alpha_with_png_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            left = root / "left.png"
            right = root / "right.png"
            Image.new("RGBA", (20, 20), (255, 0, 0, 128)).save(left)
            Image.new("RGBA", (20, 20), (0, 0, 255, 0)).save(right)

            prepared = prepare_reference_candidate_previews(
                [
                    {
                        "candidate_id": "cand_009",
                        "ref_type": "figure_ref",
                        "source_media_paths": [str(left), str(right)],
                        "source_bboxes": [[0, 0, 20, 20], [20, 0, 40, 20]],
                    }
                ],
                output_dir=root / "candidate_previews",
            )

            preview_path = Path(str(prepared[0]["preview_media_path"]))
            self.assertEqual(preview_path.suffix, ".png")
            with Image.open(preview_path) as stitched:
                self.assertEqual(stitched.mode, "RGBA")

    def test_prepare_reference_candidate_previews_handles_low_grid_score_layout(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            a = root / "a.jpg"
            b = root / "b.jpg"
            c = root / "c.jpg"
            Image.new("RGB", (20, 20), "red").save(a)
            Image.new("RGB", (20, 20), "blue").save(b)
            Image.new("RGB", (20, 20), "green").save(c)

            prepared = prepare_reference_candidate_previews(
                [
                    {
                        "candidate_id": "cand_010",
                        "ref_type": "figure_ref",
                        "source_media_paths": [str(a), str(b), str(c)],
                        "source_bboxes": [[0, 0, 20, 20], [30, 10, 50, 30], [60, 0, 80, 20]],
                    }
                ],
                output_dir=root / "candidate_previews",
            )

            preview_path = Path(str(prepared[0]["preview_media_path"]))
            self.assertTrue(preview_path.is_file())
            self.assertEqual(preview_path.suffix, ".png")
            with Image.open(preview_path) as stitched:
                self.assertEqual(stitched.size, (80, 30))


class ReferenceContextCardTests(unittest.TestCase):
    def test_context_card_filters_result_sentences_from_intro_and_setup(self) -> None:
        references = assign_reference_ids(
            [
                {
                    "candidate_id": "cand_004",
                    "doc_order": 4,
                    "ref_type": "figure_ref",
                    "citation_hint": "Figure 4",
                    "caption_text": (
                        "Figure 4. Accuracy on GSM8K under zero-shot evaluation. "
                        "We compare the proposed method against the baseline with the same metric. "
                        "The proposed method achieves higher accuracy than the baseline."
                    ),
                    "source_media_paths": ["/tmp/fig4.png"],
                    "note": None,
                }
            ]
        )
        cards = build_reference_context_cards(
            references,
            "As shown in Figure 4, we evaluate both methods on GSM8K under the zero-shot setting.",
        )

        self.assertEqual(cards[0]["reference_id"], "ref_001")
        self.assertIn("Accuracy on GSM8K under zero-shot evaluation", cards[0]["introduction"])
        self.assertIn("compare the proposed method against the baseline", cards[0]["introduction"])
        self.assertNotIn("higher accuracy", cards[0]["introduction"])

    def test_context_card_keeps_grouped_multi_image_figure_stable(self) -> None:
        references = assign_reference_ids(
            [
                {
                    "candidate_id": "cand_008",
                    "doc_order": 8,
                    "ref_type": "figure_ref",
                    "citation_hint": "Figure 8",
                    "caption_text": "Figure 8. Training curves on the benchmark.",
                    "source_media_paths": ["/tmp/a.jpg", "/tmp/b.jpg"],
                    "note": None,
                }
            ]
        )
        cards = build_reference_context_cards(references, "Figure 8 reports the training curves for the compared methods.")

        self.assertEqual(len(cards), 1)
        self.assertEqual(cards[0]["reference_id"], "ref_001")
        self.assertEqual(cards[0]["media_paths"], ["/tmp/a.jpg", "/tmp/b.jpg"])
        self.assertIn("Training curves on the benchmark", cards[0]["introduction"])

    def test_sanitize_reference_introduction_drops_observation_style_caption_text(self) -> None:
        introduction = sanitize_reference_introduction(
            "Figure 4. Logit dynamics comparison for Qwen3-4B-Base at Epoch 3 between WMSS and standard SFT. "
            "The figure shows saturation of both correct-token and incorrect-token logits."
        )

        self.assertEqual(
            introduction,
            "Logit dynamics comparison for Qwen3-4B-Base at Epoch 3 between WMSS and standard SFT.",
        )

    def test_hydrate_reference_context_on_nodes_only_updates_selected_refs(self) -> None:
        doc = {
            "nodes": [
                {"id": "ref_001", "type": "figure_ref", "caption_text": "Figure 4. Training curves."},
                {"id": "graph_ref_2", "type": "table_ref", "caption_text": None},
            ]
        }
        hydrated = hydrate_reference_context_on_nodes(
            doc,
            [
                {
                    "reference_id": "ref_001",
                    "introduction": "Training curves for the compared methods. Methods are evaluated under the same zero-shot setting.",
                }
            ],
        )

        self.assertEqual(
            hydrated["nodes"][0]["introduction"],
            "Training curves for the compared methods. Methods are evaluated under the same zero-shot setting.",
        )
        self.assertIsNone(hydrated["nodes"][1]["introduction"])


if __name__ == "__main__":
    unittest.main()
