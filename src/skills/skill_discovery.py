
from pathlib import Path
import re


# Locate the project's root skills directory
PROJECT_ROOT = Path(__file__).resolve().parents[2]
SKILLS_DIR = PROJECT_ROOT / "skills"


def read_skill_metadata(skill_file):
    """
    Read the name and description from a SKILL.md file.
    Supports UTF-8 BOM and Windows/Unix line endings.
    """

    content = skill_file.read_text(encoding="utf-8")

    # Remove UTF-8 BOM and leading whitespace.
    content = content.lstrip("\ufeff").lstrip()

    # Extract YAML frontmatter.
    match = re.match(
        r"\A---[ \t]*\r?\n(.*?)\r?\n---[ \t]*(?:\r?\n|$)",
        content,
        re.DOTALL
    )

    if not match:
        raise ValueError("Invalid SKILL.md frontmatter")

    metadata = match.group(1)

    name_match = re.search(
        r"^name:\s*(.+)$",
        metadata,
        re.MULTILINE
    )

    description_match = re.search(
        r"^description:\s*(.+)$",
        metadata,
        re.MULTILINE
    )

    if not name_match or not description_match:
        raise ValueError("Missing name or description")

    name = name_match.group(1).strip().strip("\"'")
    description = description_match.group(1).strip().strip("\"'")

    if not name or not description:
        raise ValueError("Name and description cannot be empty")

    return {
        "name": name,
        "description": description,
        "path": str(skill_file)
    }
    
def discover_skills():
    """
    Discover all available skills inside the skills directory.
    """

    discovered_skills = []

    if not SKILLS_DIR.exists():
        print("Skills directory does not exist.")
        return discovered_skills

    skill_files = sorted(SKILLS_DIR.glob("*/SKILL.md"))

    for skill_file in skill_files:

        try:
            skill = read_skill_metadata(skill_file)
            discovered_skills.append(skill)

        except (ValueError, OSError) as error:
            print(f"Skipping {skill_file}: {error}")

    return discovered_skills


if __name__ == "__main__":

    skills = discover_skills()

    print("\nAvailable Skills:\n")

    for skill in skills:
        print("Name:", skill["name"])
        print("Description:", skill["description"])
        print("-" * 50)
