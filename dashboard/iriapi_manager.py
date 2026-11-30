import asyncio
import json
from datetime import UTC, datetime

from amsc_client import Client
from amsc_client.facility.config import NERSC_CONFIG

from error_manager import add_error
from nersc_api_common import (
    USER_DATE_FORMAT,
    load_credentials_card,
    monitor_job,
)
from state_manager import state

# Key of the NERSC token entry in the credentials file saved by the AmSC client
NERSC_CREDENTIALS_KEY = f"globus_{NERSC_CONFIG.globus_client_id}"


def parse_iriapi_credentials(content):
    """Return the NERSC access token and its expiration time (Unix timestamp)."""
    credentials = json.loads(content.decode("utf-8"))
    if NERSC_CREDENTIALS_KEY not in credentials:
        raise ValueError(f"Token file must include {NERSC_CREDENTIALS_KEY}")
    nersc_credentials = credentials[NERSC_CREDENTIALS_KEY]
    return nersc_credentials["access_token"], nersc_credentials["expires_at"]


def connect_to_nersc():
    """Return a NERSC facility client authenticated with the uploaded token."""
    # Use the token directly rather than the Globus authenticator, which falls
    # back to an interactive login that the dashboard cannot complete
    client = Client(token=state.iriapi_key)
    client.register_facility("nersc", token=state.iriapi_key)
    return client.facility("nersc")


async def refresh_iriapi_job(iriapi_job):
    # Refresh in a worker thread because the IRI client call is synchronous
    await asyncio.to_thread(iriapi_job.refresh)


async def monitor_iriapi_job(iriapi_job, state_variable):
    return await monitor_job(
        iriapi_job,
        state_variable,
        refresh=refresh_iriapi_job,
        is_terminal=lambda job: job.is_terminal,
        state_text=lambda job: job.state,
        is_completed=lambda job: job.state == "COMPLETED" and job.exit_code == 0,
    )


def update_iriapi_info():
    print("Updating AmSC IRI API info...")
    try:
        # Store the access token from the uploaded file in the corresponding state variable
        state.iriapi_key, expires_at = parse_iriapi_credentials(
            state.iriapi_key_dict["content"]
        )
        # Parse token expiration date from Unix timestamp
        expiration = datetime.fromtimestamp(expires_at, tz=UTC)
        # If token is not expired, update info, else set to expired/unavailable
        if expiration > datetime.now(UTC):
            # Update token expiration date
            state.iriapi_key_expiration = (
                f"Valid Until {expiration.strftime(USER_DATE_FORMAT)}"
            )
            nersc = connect_to_nersc()
            # Raise an error if the token is rejected: listing the projects requires
            # a valid token, while the resource status below is public
            nersc.projects()
            # Ping Perlmutter so the UI reflects the current IRI resource status
            perlmutter = nersc.resource("compute")
            state.iriapi_perlmutter_description = f"{perlmutter.description}"
            state.iriapi_perlmutter_status = f"{perlmutter.status}"
            print(
                f"Perlmutter status is '{state.iriapi_perlmutter_status}' with description '{state.iriapi_perlmutter_description}'"
            )
        else:
            # Reset token expiration date
            state.iriapi_key_expiration = (
                f"Expired On {expiration.strftime(USER_DATE_FORMAT)}"
            )
            # Reset Perlmutter status
            state.iriapi_perlmutter_description = "Unavailable"
            state.iriapi_perlmutter_status = "unavailable"
            title = "Unable to find a valid AmSC IRI API token"
            msg = (
                f"AmSC IRI API token expired on {expiration.strftime(USER_DATE_FORMAT)}"
            )
            add_error(title, msg)
            print(msg)
    except Exception as e:
        print(f"An unexpected error occurred when connecting to AmSC IRI API:\n{e}")
        # Reset key expiration date
        state.iriapi_key_expiration = "Unavailable"
        # Reset Perlmutter status
        state.iriapi_perlmutter_description = "Unavailable"
        state.iriapi_perlmutter_status = "unavailable"
        title = "Unable to connect to NERSC"
        msg = f"Error occurred when connecting to NERSC through the AmSC IRI API: {e}"
        add_error(title, msg)
        print(msg)


@state.change("iriapi_key_dict")
def load_iriapi_credentials(**kwargs):
    # Skip if triggered on server ready (all state variables marked as modified)
    if len(state.modified_keys) == 1 and state.iriapi_key_dict is not None:
        print("Loading AmSC IRI API credentials...")
        # Decode and immediately validate the uploaded token file
        update_iriapi_info()


def load_iriapi_card():
    print("Setting AmSC IRI API card...")
    load_credentials_card(
        key_dict_variable="iriapi_key_dict",
        key_file_label="Token File",
        key_file_accept=".json",
        key_expiration_variable="iriapi_key_expiration",
        key_expiration_label="Token Expiration",
        perlmutter_description_variable="iriapi_perlmutter_description",
    )
