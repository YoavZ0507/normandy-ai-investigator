"""Tests of the approved Normandy extraction vocabulary and rules."""

import unittest

from investigator.graph_schema import ENTITY_TYPES, RELATIONSHIP_TYPES, build_extraction_guidance


class GraphSchemaTests(unittest.TestCase):
    def test_extraction_guidance_contains_approved_schema_and_rules(self):
        expected_entities = {
            "PERSON", "MILITARY_UNIT", "MILITARY_OPERATION", "LOCATION", "MONTH_YEAR",
            "COUNTRY", "ARMED_FORCE", "COALITION", "OTHER",
        }
        expected_directions = {
            "COMMANDS": "PERSON -> MILITARY_UNIT",
            "SUBORDINATE_TO": "MILITARY_UNIT -> MILITARY_UNIT",
            "PARTICIPATED_IN": "MILITARY_UNIT or PERSON -> MILITARY_OPERATION",
            "ATTACKED": "MILITARY_UNIT -> target",
            "DEFENDED": "MILITARY_UNIT -> target",
            "CAPTURED": "MILITARY_UNIT -> target",
            "OCCURRED_AT": "MILITARY_OPERATION -> LOCATION",
            "OCCURRED_IN": "MILITARY_OPERATION -> MONTH_YEAR",
            "SUCCEEDED": "PERSON -> PERSON",
            "BELONGS_TO_FORCE": "MILITARY_UNIT -> ARMED_FORCE",
            "FORCE_OF": "ARMED_FORCE -> COUNTRY",
            "MEMBER_OF_COALITION": "COUNTRY -> COALITION",
        }
        guidance = build_extraction_guidance()
        self.assertEqual(set(ENTITY_TYPES), expected_entities)
        self.assertEqual(set(RELATIONSHIP_TYPES), set(expected_directions))
        for entity in expected_entities:
            with self.subTest(entity=entity):
                self.assertIn(f"- {entity}: ", guidance)
        for relationship, direction in expected_directions.items():
            with self.subTest(relationship=relationship):
                self.assertIn(f"- {relationship}: {direction}", guidance)
        for rule in (
            "The subordinate unit reports to the superior unit",
            "The incoming commander succeeds the outgoing commander",
            "exact relationship categories as relationship keywords",
            "direction of each supported relationship in its description",
            "month-year precision",
            "Do not invent missing months or years",
            "supported by the current input text",
            "Do not invent facts or infer additional relationships from indirect paths",
            "A shared operation or location does not establish command or subordination",
            "Preserve uncertainty, qualifications, and explicitly conflicting accounts",
            "Preserve the original source text for citation",
        ):
            with self.subTest(rule=rule):
                self.assertIn(rule, guidance)
