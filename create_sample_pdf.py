
from pathlib import Path

import pymupdf


pages = [
    (
        "Docker",
        "Docker is a platform for building, "
        "shipping and running applications in containers. "
        "Containers package applications together "
        "with their dependencies."
    ),
    (
        "Kubernetes",
        "Kubernetes is a container orchestration platform. "
        "It automates application deployment, "
        "scaling and container management."
    ),
    (
        "Terraform",
        "Terraform is an Infrastructure as Code tool. "
        "It allows engineers to define and provision "
        "infrastructure using configuration files."
    )
]

output = Path("data/raw/cloud_tools_sample.pdf")
output.parent.mkdir(parents=True, exist_ok=True)

with pymupdf.open() as document:

    for title, text in pages:

        page = document.new_page()

        page.insert_text(
            (72, 72),
            title,
            fontsize=22
        )

        page.insert_textbox(
            pymupdf.Rect(72, 110, 520, 700),
            text,
            fontsize=12
        )

    document.save(str(output))

print(f"PDF created: {output}")
print(f"Total pages: {len(pages)}")
