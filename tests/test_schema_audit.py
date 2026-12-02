"""Schema coverage must distinguish zero-argument tools, templates and typed output."""
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from audit_tool_schemas import summarize


class SchemaAuditTest(unittest.TestCase):
    def test_coverage_categories(self):
        result=summarize({'zero':{'name':'zero','parameters':{},'response':{'type':'string'}},
                          'template':{'name':'template','required_parameters':[], 'template_response':{'id':1}},
                          'input':{'name':'input','parameters':{'type':'object'}}})
        self.assertEqual(result['tools_with_input_fields'],3)
        self.assertEqual(result['tools_with_nonempty_input_declaration'],1)
        self.assertEqual(result['tools_with_template_response'],1)
        self.assertEqual(result['tools_with_output_schema_type_or_properties'],1)
        self.assertEqual(result['top_level_field_counts']['name'],3)


if __name__=='__main__':unittest.main()
