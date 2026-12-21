/// \file template_command.hpp
/// \brief `oflm template check`: measure a chat template's geometry.
#pragma once

namespace template_command {

/// Run the template checker. argc/argv contain only arguments following
/// `oflm template` (argv[0] is the subcommand, "check").
int run(int argc, char* argv[]);

} // namespace template_command
