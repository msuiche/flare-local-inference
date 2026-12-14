# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Model licenses read from checkpoint model cards for the acceptance disclosure."""

from ignition.preparation.model_card import model_license
from ignition.preparation.protection import License


def card(directory, front_matter):
    (directory / 'README.md').write_text(f'---\n{front_matter}---\n# Model\n')
    return directory


def test_spdx_license_links_the_stored_license_file(tmp_path):
    card(tmp_path, 'license: apache-2.0\n')
    (tmp_path / 'LICENSE').write_text('Apache License')
    assert model_license(tmp_path, 'org/model', 'abc123') == License(
        'apache-2.0', 'https://huggingface.co/org/model/blob/abc123/LICENSE')


def test_discovered_license_filename_is_encoded_as_a_path(tmp_path):
    card(tmp_path, 'license: mit\n')
    (tmp_path / 'LICENSE #1.txt').write_text('MIT License')
    assert model_license(tmp_path, 'org/model', 'abc123') == License(
        'mit', 'https://huggingface.co/org/model/blob/abc123/LICENSE%20%231.txt')


def test_relative_license_link_preserves_url_syntax_under_an_overlay(tmp_path):
    carrier = tmp_path / 'base model'
    carrier.mkdir()
    card(carrier, 'license: other\nlicense_link: "legal/Conditions générales.md?raw=1#part%202"\n')
    assert model_license(carrier, 'org/model', 'abc123', subpath=carrier.name) == License(
        'other', 'https://huggingface.co/org/model/blob/abc123/base%20model/legal/'
                 'Conditions%20g%C3%A9n%C3%A9rales.md?raw=1#part%202')


def test_custom_license_uses_its_name_and_relative_link(tmp_path):
    card(tmp_path, 'license: other\nlicense_name: example-community\nlicense_link: LICENSE.md\n')
    assert model_license(tmp_path, 'org/model', 'abc123') == License(
        'example-community', 'https://huggingface.co/org/model/blob/abc123/LICENSE.md')


def test_absolute_links_are_kept_and_an_unknown_repository_links_nowhere(tmp_path):
    card(tmp_path, 'license: other\nlicense_name: terms\nlicense_link: https://example.com/terms\n')
    assert model_license(tmp_path, None, None) == License('terms', 'https://example.com/terms')
    card(tmp_path, 'license: mit\n')
    assert model_license(tmp_path, None, None) == License('mit', '')
    assert model_license(tmp_path, 'org/model', 'abc') == License('mit', 'https://huggingface.co/org/model')


def test_missing_card_or_license_records_none(tmp_path):
    assert model_license(tmp_path) is None
    card(tmp_path, 'language: en\n')
    assert model_license(tmp_path, 'org/model', 'abc') is None


def test_subpath_prefixes_repository_license_links(tmp_path):
    carrier = tmp_path / 'carrier'
    carrier.mkdir()
    card(carrier, 'license: apache-2.0\n')
    (carrier / 'LICENSE').write_text('Apache License')
    assert model_license(carrier, 'org/model', 'abc123', subpath='carrier') == License(
        'apache-2.0', 'https://huggingface.co/org/model/blob/abc123/carrier/LICENSE')

    card(carrier, 'license: other\nlicense_name: example-community\nlicense_link: LICENSE.md\n')
    assert model_license(carrier, 'org/model', 'abc123', subpath='carrier') == License(
        'example-community', 'https://huggingface.co/org/model/blob/abc123/carrier/LICENSE.md')

    card(carrier, 'license: other\nlicense_name: example-community\nlicense_link: ./LICENSE.md\n')
    assert model_license(carrier, 'org/model', 'abc123', subpath='carrier') == License(
        'example-community', 'https://huggingface.co/org/model/blob/abc123/carrier/LICENSE.md')

    card(carrier, 'license: other\nlicense_name: terms\nlicense_link: https://example.com/terms\n')
    assert model_license(carrier, 'org/model', 'abc123', subpath='carrier') == License(
        'terms', 'https://example.com/terms')

    assert model_license(carrier, None, None, subpath='carrier') == License(
        'terms', 'https://example.com/terms')
