"""Domain vocabulary and extraction guidance for the Normandy knowledge graph."""

ENTITY_TYPES = {
    "PERSON": "A commander or other relevant person.",
    "MILITARY_UNIT": "A military formation or unit.",
    "MILITARY_OPERATION": "A battle, campaign, or military operation.",
    "LOCATION": "A relevant geographic location.",
    "MONTH_YEAR": "A month and year, such as June 1944.",
    "COUNTRY": "A country associated with a force or coalition.",
    "ARMED_FORCE": "A national military service or armed organization.",
    "COALITION": "A wartime coalition, such as the Allies or Axis.",
    "OTHER": "Another relevant entity that does not fit the specific types.",
}

RELATIONSHIP_TYPES = {
    "COMMANDS": "PERSON -> MILITARY_UNIT. The person commands the unit.",
    "SUBORDINATE_TO": "MILITARY_UNIT -> MILITARY_UNIT. The subordinate unit reports to the superior unit.",
    "PARTICIPATED_IN": "MILITARY_UNIT or PERSON -> MILITARY_OPERATION. The unit or person participates in the operation.",
    "ATTACKED": "MILITARY_UNIT -> target. The unit attacks the target.",
    "DEFENDED": "MILITARY_UNIT -> target. The unit defends the target.",
    "CAPTURED": "MILITARY_UNIT -> target. The unit captures the target.",
    "OCCURRED_AT": "MILITARY_OPERATION -> LOCATION. The operation takes place at the location.",
    "OCCURRED_IN": "MILITARY_OPERATION -> MONTH_YEAR. The operation takes place during that month and year.",
    "SUCCEEDED": "PERSON -> PERSON. The incoming commander succeeds the outgoing commander in command.",
    "BELONGS_TO_FORCE": "MILITARY_UNIT -> ARMED_FORCE. The unit belongs to the armed force.",
    "FORCE_OF": "ARMED_FORCE -> COUNTRY. The armed force belongs to the country.",
    "MEMBER_OF_COALITION": "COUNTRY -> COALITION. The country is affiliated with the wartime coalition.",
}


def build_extraction_guidance() -> str:
    """Generate the extraction guidance inserted into LightRAG's prompt."""
    entities = "\n".join(f"- {name}: {description}" for name, description in ENTITY_TYPES.items())
    relationships = "\n".join(f"- {name}: {description}" for name, description in RELATIONSHIP_TYPES.items())
    return f"""Use the following exact entity types for the Normandy campaign knowledge graph. Use OTHER for a relevant entity that does not fit the specific types.

Entity types:
{entities}

Relationship categories and direction (source -> target):
{relationships}

Use the appropriate exact relationship categories as relationship keywords, separated by commas when multiple categories apply. Put the acting or subordinate entity first as defined above. Explicitly identify both entities and the direction of each supported relationship in its description, even if the stored endpoints are reordered.

Temporal rules:
- Represent graph dates at month-year precision, using the format Month YYYY (for example, June 1944).
- If a full date is given, represent its month and year in the graph. Keep supported month-year context in relationship descriptions, especially for command, succession, and operational activity.
- Create MONTH_YEAR entities only when both month and year are established by the input text. Do not invent missing months or years. Preserve explicitly supported uncertainty and date ranges.

Source-grounding rules:
- Extract only entities and relationships supported by the current input text. Do not invent facts or infer additional relationships from indirect paths in the graph.
- A shared operation or location does not establish command or subordination. Distinguish operational subordination, national armed-force membership, and coalition affiliation.
- Keep entity naming consistent. Merge or identify aliases only when supported by the text.
- Preserve uncertainty, qualifications, and explicitly conflicting accounts in the descriptions. Do not turn an uncertain or disputed claim into a confirmed fact.
- Use the original passage as the evidence for every extracted claim. Preserve the original source text for citation."""
